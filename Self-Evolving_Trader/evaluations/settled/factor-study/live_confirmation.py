from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

from sim import entry_confirmation
from sim.attribution import compare, FIELDS
from sim.basket import timestamp, utc
from sim.group_ledger import cohorts, initialize, read, frozen, commit, verify
from sim.live_table import write
from sim.model_set import save
from sim.synchronized import targets

FIRST = timestamp("2026-12-26T12:00:00Z")
OUTPUT = Path("evaluations/live/confirmation")
ROOT = Path("evaluations/settled/factor-study")
REFERENCE = Path("evaluations/live/relative")
PRIMARY = "adaptive-6h-direction-first-selloff-momentum"
BASES = [PRIMARY, "relative-" + PRIMARY]
PREFIX = "confirm-"


def checksum(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def begin(market):
    ref = market / "synchronized"
    source = read(ref / "trial.json")
    family = read(REFERENCE / "trial.json")
    if not source["start"] < FIRST < source["end"]:
        raise ValueError("试验不在同一盘口时间范围")
    specs = {}
    for name in BASES:
        parent = REFERENCE / name / "model.json"
        if family["versions"][name] != checksum(parent):
            raise ValueError("原账户模型摘要不符")
        specs[name] = read(parent)
        specs[PREFIX + name] = entry_confirmation.configure(specs[name])
    definitions = ROOT / "models"
    names = list(specs)
    signatures = save(definitions, specs)
    models, identity = cohorts(definitions, names, FIRST, source["end"])
    if signatures != identity["versions"] or not all(signatures[n] == family["versions"][n] for n in BASES):
        raise ValueError("入选复核组的基准模型与原账户不同")
    program = Path(entry_confirmation.__file__).resolve().parent.parent
    files = read(program / "evaluations/settled/source.sha256.json")
    assert files["sha256"] == "4103416a9cbf7153fb4702919347a3203ba3ad07e91d08a8e155b4cc4727b451"
    assert all(checksum(program / path) == value for path, value in files["files"].items())
    assert all(identity[k] == source[k] for k in ("capital", "symbols", "asof"))
    anchor = FIRST - ((FIRST - timestamp(identity["asof"])) // (144 * 3600)) * 144 * 3600
    manifest = dict(
        identity,
        forecast_start=anchor,
        code=files["sha256"],
        parent=checksum(ref / "trial.json"),
        script=checksum(Path(__file__)),
        delay=source["delay"],
        timeout=source["timeout"],
        lead=source["lead"],
    )
    initialize(OUTPUT, definitions, manifest)
    return ref, models, manifest


def prepare(market, ref, models, manifest, at):
    assert manifest["start"] <= at < manifest["end"] and at % 3600 == 0
    parent = ref / "events" / str(at) / "decision.json"
    before = read(parent)
    assert before["boundary"] == at and before["input_end"] == at - 3600
    file = OUTPUT / "events" / str(at) / "decision.json"
    if not file.exists():
        assert before["issued_ms"] <= time.time_ns() // 1000000 < at * 1000
        plan = targets(market, dict(manifest, start=manifest["forecast_start"]), models, at)
        issued = time.time_ns() // 1000000
        assert issued < at * 1000
        for value in plan.values():
            assert value["volume"] == before["targets"]["rate"]["volume"]
            assert value["due"] == ((at - FIRST) % (6 * 3600) == 0)
        frozen(
            file,
            dict(
                boundary=at,
                issued_ms=issued,
                input_end=at - 3600,
                due=before["due"],
                targets=plan,
                parent=checksum(parent),
            ),
        )
    event = read(file)
    assert event["parent"] == checksum(parent) and before["issued_ms"] <= event["issued_ms"] < at * 1000
    print("entry", utc(at), round(at - event["issued_ms"] / 1000, 1), checksum(file)[:12], flush=True)
    for name in BASES:
        a, b = [event["targets"][k] for k in (name, PREFIX + name)]
        dif = sum(abs(b["weights"][s] - a["weights"][s]) for s in manifest["symbols"])
        print("comparison", name, a["due"], a["weak"], round(dif, 7), flush=True)


def record_results(manifest, at):
    summary = verify(OUTPUT)
    assert summary["through"] == at and len(summary["rows"]) == 4
    rows = {r["group"]: r for r in summary["rows"]}
    hours = summary["hours"]
    costs = {}
    if hours:
        measured, by_symbol = compare(OUTPUT, list(rows), None, None)
        assert all(r[5] == 0 for r in measured) and len(by_symbol) == 80
        write(OUTPUT / "costs.csv", ["模型", *FIELDS], measured)
        write(OUTPUT / "instrument-costs.csv", ["模型", "合约", *FIELDS], by_symbol)
        costs = {r[0]: r for r in measured}
    result = []
    for name in BASES:
        for prefix in ("", PREFIX):
            key = prefix + name
            account = rows[key]
            state = read(OUTPUT / key / "paper.json")
            assert state["first"] == FIRST and len(state["hours"]) == hours
            target = next(row for row in reversed(state["forecasts"]) if row["allocation"]["scheduled"])
            delta = (account["net"] - rows[name]["net"]) / hours if hours else None
            values = costs.get(key)
            result.append(
                [
                    key,
                    "分批动量" if name == PRIMARY else "分批动量与相对收益调仓",
                    "入选复核" if prefix else "原规则",
                    utc(FIRST),
                    utc(at),
                    hours,
                    account["net"],
                    account["rate"],
                    delta,
                    account["drawdown"],
                    account["fills"],
                    utc(target["boundary"]),
                    values[9] if values else 0,
                    values[10] if values else 0,
                    values[7] if values else 0,
                    values[11] if values else 0,
                ]
            )
        print("net", name, hours, *[round(v[6], 6) for v in result[-2:]], flush=True)
    write(
        OUTPUT / "compare.csv",
        [
            "模型",
            "组合",
            "选币规则",
            "开始 UTC",
            "截止 UTC（不含）",
            "自然小时",
            "净收益 USDT",
            "每小时净收益 USDT",
            "每小时较原组合净增益",
            "最大回撤 %",
            "累计成交数",
            "最近调仓 UTC",
            "已结算手续费",
            "已结算资金费净支出",
            "已结算价差滑点",
            "预计退出成本变化",
        ],
        result,
    )
    print(
        "verified", len(rows), hours, sum(r["fills"] for r in rows.values()), checksum(OUTPUT / "compare.csv")
    )


def settle(at, ref, models, manifest):
    assert FIRST <= at <= manifest["end"] and at % 3600 == 0 and read(ref / "status.json")["through"] >= at
    for tick in range(FIRST, at + 1, 3600):
        home = OUTPUT / "events" / str(tick)
        parent = ref / "events" / str(tick)
        decision = None if tick == manifest["end"] else read(home / "decision.json")
        if decision:
            assert decision["parent"] == checksum(parent / "decision.json")
            base = read(parent / "decision.json")
            assert base["issued_ms"] <= decision["issued_ms"] < tick * 1000
            assert base["due"] == decision["due"]
        payment = None if tick == manifest["end"] else read(parent / "funding.json")
        market = read(parent / "market.json")
        if (OUTPUT / "status.json").exists() and read(OUTPUT / "status.json")["through"] >= tick:
            assert market == read(home / "market.json")
            if payment:
                assert payment == read(home / "funding.json")
            continue
        commit(OUTPUT, manifest, models, decision, market, payment)
    record_results(manifest, at)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("init", "prepare", "settle"))
    cli.add_argument("source", type=Path)
    cli.add_argument("when", type=int)
    args = cli.parse_args()
    source, models, manifest = begin(args.source)
    if args.action == "init":
        print(
            "ready",
            len(models),
            utc(manifest["forecast_start"]),
            utc(FIRST),
            utc(manifest["end"]),
            manifest["script"],
        )
    elif args.action == "prepare":
        prepare(args.source, source, models, manifest, args.when)
    else:
        settle(args.when, source, models, manifest)
