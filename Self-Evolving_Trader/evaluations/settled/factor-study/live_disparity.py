from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import time

import numpy as np

from live_inputs import HOME, STUDY, extract
from sim.attribution import compare, FIELDS
from sim.basket import timestamp, utc
from sim.group_ledger import initialize, cohorts, commit, verify, read, frozen
from sim.live_table import write
from sim.model_set import save

FIRST = timestamp("2026-12-26T12:00:00Z")
OUTPUT = Path("evaluations/live/disparity")
OPTIONS = {f"positions-{hours}h": hours for hours in (6, 12, 24)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_weights(names, folder):
    receipt = read(folder / "issued.json")
    when = receipt["time"]
    assert receipt["issued_ms"] < 1000 * when
    expected = receipt["sha256"]
    assert digest(folder / "factors.csv") == expected["factors.csv"]
    with (folder / "factors.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))[1:]
    assert [r[2] for r in rows] == names and len(names) == 20
    for row in rows:
        name = row[2] + ".json"
        assert expected[name] == digest(folder / name)
        raw = read(folder / name)
        assert raw["asof_ms"] <= receipt["issued_ms"] and raw["time"] == when
        rebuilt = extract(raw)
        assert rebuilt[:3] == row[:3] and row[0] == utc(when) and row[1] == utc(when - 3600)
        np.testing.assert_allclose(rebuilt[3:], np.asarray(row[3:], float), atol=1e-9, rtol=1e-8)
    values = np.array([float(r[8]) for r in rows])
    assert np.isfinite(values).all() and np.ptp(values) > 0
    order = np.argsort(values, kind="stable")
    target = np.zeros(len(values))
    target[order[:4]] = -0.125
    target[order[-4:]] = 0.125
    return dict(zip(names, target.tolist()))


def create(market):
    peer = market / "synchronized"
    base = read(peer / "trial.json")
    template = read(peer / "rate/model.json")
    assert FIRST > base["start"] and FIRST < base["end"]
    variants = {}
    for name, stride in OPTIONS.items():
        rule = dict(
            factor="top_position_over_global_accounts",
            stride=stride,
            lookback=1,
            k=4,
            mode="both",
            direction=1,
            sample_seconds=300,
            aggregation="geometric_mean",
            min_samples=8,
        )
        variant = dict(
            template,
            fit_end="2026-12-25T00:00:00Z",
            reinvest=False,
            lead_sec=base["lead"],
            spec=dict(template["spec"], members=[rule], stagger=False),
        )
        variants[name] = variant
    folder = STUDY / "gap-models"
    identity = save(folder, variants)
    models, details = cohorts(folder, list(variants), FIRST, base["end"])
    assert identity == details["versions"] and details["symbols"] == base["symbols"]
    spec = dict(
        details,
        delay=base["delay"],
        lead=base["lead"],
        timeout=base["timeout"],
        script=digest(Path(__file__)),
        acquisition=digest(Path(__file__).with_name("live_inputs.py")),
        parent=digest(peer / "trial.json"),
        formation_end="2026-01-01",
        observed_history_end="2026-12-25",
        selection=digest(STUDY / "direct-summary.csv"),
    )
    initialize(OUTPUT, folder, spec)
    return peer, models, spec


def prepare(peer, models, spec, at):
    assert FIRST <= at < spec["end"] and at % 3600 == 0
    decision = OUTPUT / "events" / str(at) / "decision.json"
    base = peer / "events" / str(at) / "decision.json"
    original = read(base)
    assert original["boundary"] == at and original["input_end"] == at - 3600
    if not decision.is_file():
        assert original["issued_ms"] <= time.time_ns() // 1000000 < at * 1000
        shared = original["targets"]["rate"]
        plans = {}
        for name, stride in OPTIONS.items():
            aligned = at - ((at - FIRST) % (stride * 3600))
            inputs = HOME / str(aligned)
            signal = source_weights(spec["symbols"], inputs)
            plans[name] = dict(
                shared,
                due=(aligned == at),
                stride=stride,
                reinvest=False,
                weights=signal,
                observed=aligned,
                source=digest(inputs / "issued.json"),
            )
        now = time.time_ns() // 1000000
        assert now < at * 1000
        frozen(
            decision,
            dict(
                issued_ms=now,
                boundary=at,
                input_end=at - 3600,
                due=original["due"],
                targets=plans,
                parent=digest(base),
            ),
        )
    record = read(decision)
    assert record["parent"] == digest(base) and original["issued_ms"] <= record["issued_ms"] < 1000 * at
    print(
        "gap",
        utc(at),
        round(at - record["issued_ms"] / 1000, 1),
        digest(decision)[:14],
        [name for name, row in record["targets"].items() if row["due"]],
        flush=True,
    )


def settle(peer, models, spec, at):
    assert FIRST <= at <= spec["end"] and read(peer / "status.json")["through"] >= at
    for tick in range(FIRST, at + 1, 3600):
        home = OUTPUT / "events" / str(tick)
        market = peer / "events" / str(tick)
        signal = payment = None
        if tick < spec["end"]:
            signal = read(home / "decision.json")
            assert signal["parent"] == digest(market / "decision.json")
            payment = read(market / "funding.json")
        snapshot = read(market / "market.json")
        if (OUTPUT / "status.json").exists() and read(OUTPUT / "status.json")["through"] >= tick:
            assert snapshot == read(home / "market.json")
            if payment:
                assert payment == read(home / "funding.json")
            continue
        commit(OUTPUT, spec, models, signal, snapshot, payment)
    status = verify(OUTPUT)
    assert status["through"] == at and len(status["rows"]) == len(OPTIONS)
    summary = {r["group"]: r for r in status["rows"]}
    costs = {}
    if status["hours"]:
        ledger, info = compare(OUTPUT, list(OPTIONS), None, None)
        assert all(r[5] == 0 for r in ledger) and len(info) == 60
        write(OUTPUT / "costs.csv", ["模型", *FIELDS], ledger)
        write(OUTPUT / "instrument-costs.csv", ["模型", "合约", *FIELDS], info)
        costs = {r[0]: r for r in ledger}
    table = []
    for key, interval in OPTIONS.items():
        row = summary[key]
        cost = costs.get(key)
        table.append(
            [
                key,
                interval,
                utc(FIRST),
                utc(at),
                status["hours"],
                row["net"],
                row["rate"],
                row["drawdown"],
                row["fills"],
                cost[9] if cost else 0,
                cost[10] if cost else 0,
                cost[7] if cost else 0,
            ]
        )
    write(
        OUTPUT / "compare.csv",
        [
            "模型",
            "调仓间隔小时",
            "开始 UTC",
            "截至 UTC（不含）",
            "自然小时",
            "累计净收益 USDT",
            "每小时净收益 USDT",
            "最大回撤 %",
            "累计成交数",
            "已结算手续费",
            "资金费净支出",
            "价差滑点",
        ],
        table,
    )
    print(
        "verified",
        3,
        status["hours"],
        sum(v["fills"] for v in summary.values()),
        digest(OUTPUT / "compare.csv"),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("init", "prepare", "settle"))
    cli.add_argument("root", type=Path)
    cli.add_argument("time", type=int)
    args = cli.parse_args()
    peer, models, spec = create(args.root)
    if args.action == "prepare":
        prepare(peer, models, spec, args.time)
    elif args.action == "settle":
        settle(peer, models, spec, args.time)
    else:
        a = source_weights(spec["symbols"], HOME / str(FIRST))
        assert sum(abs(x) for x in a.values()) == 1 and sum(a.values()) == 0
        print("ready", len(models), utc(FIRST), utc(spec["end"]), spec["script"])
