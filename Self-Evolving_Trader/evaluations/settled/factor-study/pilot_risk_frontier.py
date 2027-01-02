from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_portfolio_verification import BASE, FIRST, SOURCE, STAMPS, calculate, params
from pilot_signal_refresh import MOVES, PREVIOUS, ROUTES, load_routes
from pilot_signal_refresh import SPEC as REFRESH
from pressure_audit import HOME

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.risk_frontier import difference, scaled, select
from sim.risk_paths import HEAD, candidate_windows
from sim.signal_refresh import guard

OUTPUT = HOME / "return-risk-frontier-243"
PLAN = OUTPUT.with_suffix(".json")
KEY = "b7b86f419db7ab04d3b6a1c288ec96705a0a9c0ac9eff03d48207a029ba12632"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/risk_frontier.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        saved = read(proof)
        require(
            all(saved[k] == v for k, v in check.items())
            and all(digest(OUTPUT / k) == v for k, v in saved["files"].items()),
            "实验结果已变化",
        )
        return None
    return check


MODELS = []
STRATEGY = {}
DATES = {}
REFERENCE = {}
ATTR = ["编号", "环境", "名单", "剔除", "起始月", "起点", "家族", "复核", "复投", "补充比例"]
DELTA = ["净差", "回撤差", "最差日损差", "尾部差", "穿透差", "严格改善"]


def assemble():
    load_routes()
    for (e, a, b, k), route in ROUTES.items():
        for r in SPEC["复核"]:
            rule = REFRESH["门槛"][r]
            value, aggregate = MOVES[e, a, rule[-1]]
            STRATEGY[e, a, b, k, r] = guard(route, value, aggregate, rule, REFRESH["样本"])[0]
    for k in SPEC["家族"]:
        for r in SPEC["复核"]:
            for f in SPEC["复投"]:
                for ratio in SPEC["补充"] if k >= 0 else [0]:
                    MODELS.append((k, r, f, ratio))
    DATES["base"] = MODELS.index(tuple(SPEC["原版"]))
    DATES["candidate"] = MODELS.index(tuple(SPEC["主项"]))
    DATES["cut"] = STAMPS.index(SPEC["分割"])
    DATES["first"] = STAMPS.index(SPEC["早期"])
    DATES["end"] = len(STAMPS)


def route_of(key):
    i, e, a, b = key
    k, r, f, ratio = MODELS[i]
    src = STRATEGY[e, a, b, k, r]
    regular = BASE[e, a, b].active if k >= 0 else np.ones(len(STAMPS), dtype=bool)
    return scaled(src, regular, f, ratio, SPEC)


def score(key):
    _i, e, a, _b = key
    route = route_of(key)
    cfg = params(e, SPEC["杠杆"])
    values, _, _ = calculate(route, SOURCE[a], cfg, DATES["first"], DATES["cut"], False)
    return values


def evaluate(key):
    i, e, a, b = key
    route = route_of(key)
    cfg = params(e, SPEC["杠杆"])
    records = []
    samples = {}
    for label, j in [("全程", 0), *FIRST.items()]:
        if a and label != "全程" and j < DATES["cut"]:
            continue
        record = label in ("全程", "2026-01")
        metrics, ledger, trace = calculate(route, SOURCE[a], cfg, j, DATES["end"], record)
        records.append([*key, label, STAMPS[j], *MODELS[i], *metrics])
        if record:
            samples[label] = (ledger, trace)
            if label == "全程" and i == DATES["base"]:
                old, orders = PREVIOUS[e, a, b, -1]
                np.testing.assert_allclose(ledger, old, rtol=0, atol=1e-6)
                np.testing.assert_allclose(trace, orders, rtol=0, atol=1e-6)
    checks = []
    for left in candidate_windows(route, 30):
        if a and left < DATES["cut"]:
            continue
        metrics, ledger, _ = calculate(route, SOURCE[a], cfg, left, left + 30, False)
        checks.append([*key, STAMPS[left], *metrics])
        if metrics[21]:
            _, ledger, orders = calculate(route, SOURCE[a], cfg, left, left + 30, True)
            samples[str(STAMPS[left])] = (ledger, orders)
    return records, checks, samples


def execute(workers, folder, meta, t):
    first = DATES["base"]
    candidate = DATES["candidate"]
    jobs = [(i, e, 0, 0) for i in range(len(MODELS)) for e in SPEC["环境"]]
    evaluate((first, 0, 0, 0))
    prepared = time.monotonic()
    print("原始账户逐笔一致", len(jobs), prepared - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        stats = list(pool.map(score, jobs, chunksize=4))
        comparisons = [
            difference(stats[first * 2 + e], v) for (_, e, _, _), v in zip(jobs, stats, strict=True)
        ]
        chosen, passed = select(np.asarray(comparisons, dtype=float).reshape(-1, 2, len(DELTA)), MODELS)
        picks = sorted({first, candidate, *chosen})
        selected = time.monotonic()
        grid = [(i, e, a, b) for i in picks for e in SPEC["环境"] for a in (0, 1) for b in (0, 1)]
        print("筛选完成", int(passed.sum()), picks, selected - prepared, flush=True)
        test = list(pool.map(evaluate, grid))
    folder.mkdir(exist_ok=True, parents=True)
    records = {}
    days = {}
    executions = {}
    windows = []
    for key, (rows, batch, examples) in zip(grid, test, strict=True):
        windows.extend(batch)
        for row in rows:
            ident = tuple(row[:5])
            require(ident not in records, "重复账户")
            records[ident] = row
        for label, (ledger, trace) in examples.items():
            name = "_".join(map(str, (*key, label)))
            days[name] = ledger
            executions[name] = trace
    for (i, e, a, b, label), row in records.items():
        base = records[(first, e, a, b, label)]
        row.extend(
            difference(base[len(ATTR) : len(ATTR) + len(HEAD)], row[len(ATTR) : len(ATTR) + len(HEAD)])
        )
    screening = [[*k, *MODELS[k[0]], *r, *d] for k, r, d in zip(jobs, stats, comparisons, strict=True)]
    tables = [
        ("training.csv", ATTR[:4] + ATTR[6:] + HEAD + DELTA, screening),
        ("accounts.csv", ATTR + HEAD + DELTA, list(records.values())),
        ("windows.csv", ATTR[:4] + ["开始"] + HEAD, windows),
    ]
    for name, header, rows in tables:
        require(all(len(header) == len(v) for v in rows), "账户记录字段错误")
        write_csv(folder / name, header, rows)
    np.savez_compressed(folder / "days.npz", **days)
    np.savez_compressed(folder / "fills.npz", **executions)
    files = {
        name: digest(folder / name)
        for name in ("training.csv", "accounts.csv", "windows.csv", "days.npz", "fills.npz")
    }
    proof = {
        **meta,
        "files": files,
        "control": first,
        "primary": candidate,
        "selected": chosen,
        "trained": len(MODELS),
        "acceptable": int(passed.sum()),
        "verified": len(records),
        "passed": sum(v[5 + 21] for v in windows),
        "long": sum(v[len(ATTR) + 21] for v in records.values()),
        "prep": prepared - t,
        "screen": selected - prepared,
        "elapsed": time.monotonic() - t,
    }
    frozen(folder / "proof.json", proof)
    print("完成", len(records), len(windows), proof["passed"], proof["long"], proof["elapsed"])


def main(workers):
    start = time.monotonic()
    meta = verified()
    if meta is None:
        return
    assemble()
    execute(workers, OUTPUT, meta, start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
