from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time

import httpx
import numpy as np

from live_inputs import COLS, STUDY, observe, extract
from live_disparity import source_weights, digest
from sim.attribution import compare, FIELDS
from sim.basket import utc, timestamp
from sim.group_ledger import cohorts, commit, frozen, initialize, read, verify
from sim.live_table import write
from sim.model_set import save
from sim.participant_weights import compose

FIRST = timestamp("2026-12-26T15:00:00Z")
OUTPUT = Path("evaluations/live/participation")
OBSERVED = STUDY / "participant-inputs"
OPTIONS = {
    "relative-ratio": (True, 0.0),
    "relative-ratio-buffer": (True, 0.25),
    "global-accounts": (False, 0.0),
    "global-accounts-buffer": (False, 0.25),
}
INTERVAL = 21600


def begin(market):
    peer = market / "synchronized"
    specification = read(peer / "trial.json")
    template = read(peer / "rate/model.json")
    assert specification["start"] < FIRST < specification["end"]
    models = {}
    for name, (large, bonus) in OPTIONS.items():
        rule = dict(
            factor="position_over_accounts" if large else "inverse_account_ratio",
            lookback=1,
            interval_seconds=300,
            min_samples=8,
            preference=bonus,
            k=4,
            mode="both",
            stride=6,
        )
        models[name] = dict(
            template,
            spec=dict(template["spec"], members=[rule], stagger=False),
            reinvest=False,
            fit_end="2026-12-25T00:00:00Z",
            lead_sec=specification["lead"],
        )
    folder = STUDY / "participant-models"
    versions = save(folder, models)
    inputs, identity = cohorts(folder, list(OPTIONS), FIRST, specification["end"])
    assert versions == identity["versions"] and identity["symbols"] == specification["symbols"]
    program = Path(compose.__code__.co_filename).resolve().parent.parent
    proof = read(program / "evaluations/settled/source.sha256.json")
    assert proof["sha256"] == "127e78c9aae49e8217caa75bcde851b62da647d175162a8650bca34a40bc783d"
    assert all(digest(program / k) == v for k, v in proof["files"].items())
    stamp = dict(
        identity,
        code=proof["sha256"],
        parent=digest(peer / "trial.json"),
        delay=specification["delay"],
        lead=specification["lead"],
        timeout=specification["timeout"],
        script=digest(Path(__file__)),
        dependencies={
            k: digest(STUDY / k)
            for k in (
                "live_inputs.py",
                "live_disparity.py",
                "crowd-summary.csv",
                "retention-summary.csv",
                "ranking-checked.csv",
            )
        },
    )
    initialize(OUTPUT, folder, stamp)
    return peer, inputs, stamp


def acquire(manifest, at):
    assert FIRST <= at < manifest["end"] and (at - FIRST) % INTERVAL == 0 and at - 3600 < time.time() < at
    destination = OBSERVED / str(at)
    destination.mkdir(parents=True, exist_ok=True)
    names = manifest["symbols"]
    with httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], timeout=13.0, trust_env=False) as client:
        with ThreadPoolExecutor(max_workers=2) as pool:
            data = list(pool.map(lambda s: observe(client, destination, at, s), names))
    rows = [extract(v) for v in data]
    assert np.isfinite(np.asarray([r[3:] for r in rows])).all() and len(rows) == 20
    table = destination / "factors.csv"
    write(table, COLS, rows)
    identity = {f.name: digest(f) for f in destination.glob("*USDT.json")}
    identity["factors.csv"] = digest(table)
    assert len(identity) == 21
    file = destination / "issued.json"
    if not file.exists():
        stamp = time.time_ns() // 1000000
        assert stamp < at * 1000
        frozen(file, dict(sha256=identity, time=at, issued_ms=stamp))
    assert read(file)["sha256"] == identity and read(file)["time"] == at
    print("snapshot", utc(at), len(rows), at - read(file)["issued_ms"] / 1000, digest(file))


def proposals(manifest, t):
    selection = t - (t - FIRST) % INTERVAL
    folder = OBSERVED / str(selection)
    symbols = manifest["symbols"]
    reference = source_weights(symbols, folder)
    with (folder / "factors.csv").open(encoding="utf-8-sig") as stream:
        rows = {v[2]: dict(large=float(v[9]), accounts=float(v[10])) for v in list(csv.reader(stream))[1:]}
    if selection == FIRST:
        previous = {k: dict.fromkeys(symbols, 0.0) for k in OPTIONS}
    else:
        last = read(OUTPUT / "events" / str(selection - INTERVAL) / "decision.json")
        previous = {name: item["weights"] for name, item in last["targets"].items()}
    plans = {k: compose(symbols, rows, large, previous[k], bonus) for k, (large, bonus) in OPTIONS.items()}
    assert plans["relative-ratio"] == reference
    assert all(sum(abs(x) for x in w.values()) == 1.0 and sum(w.values()) == 0 for w in plans.values())
    return selection, digest(folder / "issued.json"), plans


def freeze(peer, manifest, t):
    assert manifest["start"] <= t < manifest["end"] and t % 3600 == 0
    parent = peer / "events" / str(t) / "decision.json"
    base = read(parent)
    assert base["input_end"] == t - 3600 and base["boundary"] == t
    path = OUTPUT / "events" / str(t) / "decision.json"
    if not path.exists():
        assert base["issued_ms"] <= time.time_ns() // 1000000 < t * 1000
        observed, proof, targets = proposals(manifest, t)
        params = base["targets"]["rate"]
        allocation = {
            k: dict(
                params,
                due=observed == t,
                stride=6,
                reinvest=False,
                weights=w,
                observed=observed,
                source=proof,
            )
            for k, w in targets.items()
        }
        issued = time.time_ns() // 1000000
        assert issued < t * 1000
        frozen(
            path,
            dict(
                boundary=t,
                issued_ms=issued,
                input_end=t - 3600,
                targets=allocation,
                due=base["due"],
                parent=digest(parent),
            ),
        )
    record = read(path)
    assert record["parent"] == digest(parent) and base["issued_ms"] <= record["issued_ms"] < t * 1000
    print("frozen", utc(t), round(t - record["issued_ms"] / 1000, 2), digest(path), flush=True)


def settle(peer, models, manifest, t):
    assert FIRST <= t <= manifest["end"] and read(peer / "status.json")["through"] >= t
    for at in range(FIRST, t + 1, 3600):
        home = OUTPUT / "events" / str(at)
        source = peer / "events" / str(at)
        decision = payment = None
        if at < manifest["end"]:
            decision = read(home / "decision.json")
            assert decision["parent"] == digest(source / "decision.json")
            payment = read(source / "funding.json")
        market = read(source / "market.json")
        if (OUTPUT / "status.json").is_file() and read(OUTPUT / "status.json")["through"] >= at:
            assert market == read(home / "market.json")
            if payment:
                assert payment == read(home / "funding.json")
            continue
        commit(OUTPUT, manifest, models, decision, market, payment)
    status = verify(OUTPUT)
    assert status["through"] == t and len(status["rows"]) == len(OPTIONS)
    summary = {v["group"]: v for v in status["rows"]}
    hours = status["hours"]
    costs = {}
    if hours:
        ledger, by_coin = compare(OUTPUT, list(OPTIONS), None, None)
        assert len(by_coin) == 80 and all(row[5] == 0 for row in ledger)
        write(OUTPUT / "costs.csv", ["模型", *FIELDS], ledger)
        write(OUTPUT / "instrument-costs.csv", ["模型", "合约", *FIELDS], by_coin)
        costs = {row[0]: row for row in ledger}
    output = []
    for name, (large, bonus) in OPTIONS.items():
        item = summary[name]
        reference = summary[name.removesuffix("-buffer")]
        detail = costs.get(name)
        output.append(
            [
                name,
                "大户与全体账户" if large else "仅全体账户逆向",
                bonus,
                utc(FIRST),
                utc(t),
                hours,
                item["net"],
                item["rate"],
                (item["net"] - reference["net"]) / hours if hours else None,
                item["drawdown"],
                item["fills"],
                detail[9] if hours else 0,
                detail[7] if hours else 0,
                detail[10] if hours else 0,
                detail[11] if hours else 0,
            ]
        )
    write(
        OUTPUT / "compare.csv",
        [
            "模型",
            "选币依据",
            "保留幅度",
            "开始 UTC",
            "截至 UTC",
            "自然小时",
            "净收益 USDT",
            "每小时净收益",
            "较同信号原版每小时增益",
            "最大回撤 %",
            "成交笔数",
            "手续费",
            "价差和滑点",
            "资金费净支出",
            "预计退出成本变化",
        ],
        output,
    )
    print("verified", len(output), hours, sum(r[10] for r in output), digest(OUTPUT / "compare.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("init", "observe", "prepare", "settle"))
    parser.add_argument("source", type=Path)
    parser.add_argument("when", type=int)
    args = parser.parse_args()
    ref, models, manifest = begin(args.source)
    if args.action == "observe":
        acquire(manifest, args.when)
    elif args.action == "prepare":
        freeze(ref, manifest, args.when)
    elif args.action == "settle":
        settle(ref, models, manifest, args.when)
    else:
        print("ready", len(models), utc(FIRST), utc(manifest["end"]), manifest["script"])
