from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_portfolio_verification import BASE, FIRST, SOURCE, STAMPS, calculate, params
from pilot_risk_frontier import STRATEGY, assemble
from pilot_signal_refresh import PREVIOUS
from pressure_audit import HOME

from sim.bounded_exits import compare, configure, nomination, strategies
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.risk_paths import HEAD, candidate_windows

OUTPUT = HOME / "risk-bounded-exits-245"
PLAN = OUTPUT.with_suffix(".json")
KEY = "701f15ecc64ed6b066bad8d720de01b8ba5c4be4d5a9169b5a26842222fbbb0b"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/bounded_exits.py"))}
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


MODES = strategies(SPEC)
KEYS = ["编号", "环境", "名单", "剔除", "起始月", "起点"]
PARAMS = ["家族", "复核", "复投", "补充比例", "止盈", "止损", "日损率"]
CHANGE = [
    "净差",
    "回撤差",
    "最差日损差",
    "尾部差",
    "穿透差",
    "四项改善",
    "日内浮亏差",
    "低点差",
    "余量差",
    "全部改善",
]


def plan(i, e, a, b):
    action = MODES[i]
    k, r = action[:2]
    data = STRATEGY[e, a, b, k, r]
    cfg = params(e, 2)
    return configure(data, BASE[e, a, b].active, action, cfg, SPEC)


def simulate(i, e, begin, end):
    route, cfg = plan(i, e, 0, 0)
    values, _, _ = calculate(route, SOURCE[0], cfg, begin, end, False)
    return values


def train(i):
    end = STAMPS.index(SPEC["切分"])
    result = []
    for first in SPEC["起点"]:
        begin = STAMPS.index(first)
        for e in SPEC["环境"]:
            result.append(simulate(i, e, begin, end))
        if i and any(v[0] or v[5] <= 0 for v in result):
            break
    return i, result


def run(job):
    i, e, a, b = job
    route, cfg = plan(i, e, a, b)
    rows = []
    starts = []
    samples = {}
    n = len(STAMPS)
    for label, at in [("全程", 0), *FIRST.items()]:
        if a and label != "全程" and STAMPS[at] < SPEC["切分"]:
            continue
        log = label in ("全程", "2026-01")
        result, ledger, fills = calculate(route, SOURCE[a], cfg, at, n, log)
        rows.append([*job, label, STAMPS[at], *MODES[i], *result])
        if log:
            samples[label] = (ledger, fills)
            if i == 0 and label == "全程":
                old, orders = PREVIOUS[e, a, b, -1]
                np.testing.assert_array_equal(ledger, old)
                np.testing.assert_array_equal(fills, orders)
    for left in candidate_windows(route, 30):
        if a and STAMPS[left] < SPEC["切分"]:
            continue
        result, _, _ = calculate(route, SOURCE[a], cfg, left, left + 30, False)
        starts.append([*job, STAMPS[left], *result])
        if result[21]:
            _, ledger, fills = calculate(route, SOURCE[a], cfg, left, left + 30, True)
            samples[str(STAMPS[left])] = (ledger, fills)
    return rows, starts, samples


def outcomes(jobs, collected):
    data = {}
    restart = []
    book = {}
    trades = {}
    for job, (rows, windows, samples) in zip(jobs, collected, strict=True):
        restart.extend(windows)
        for row in rows:
            data[tuple(row[:5])] = row
        for name, (ledger, fills) in samples.items():
            key = "_".join(map(str, (*job, name)))
            book[key] = ledger
            trades[key] = fills
    j = len(KEYS) + len(PARAMS)
    for (i, e, a, b, t), row in data.items():
        row.extend(compare(data[0, e, a, b, t][j : j + len(HEAD)], row[j : j + len(HEAD)]))
    return list(data.values()), restart, book, trades


def main(workers):
    t = time.monotonic()
    meta = verified()
    if meta is None:
        return
    assemble()
    primary = MODES.index(tuple(SPEC["主项"]))
    run((0, 0, 0, 0))
    print("待初筛", len(MODES), time.monotonic() - t, flush=True)
    ready = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        train_set = dict(pool.map(train, range(len(MODES)), chunksize=5))
        finalists, ranks = nomination(train_set, MODES)
        chosen = sorted({0, primary, *finalists})
        picked = time.monotonic()
        print("训练通过", sum(r[2] == 4 for r in ranks), chosen, picked - ready, flush=True)
        jobs = [(i, e, a, b) for i in chosen for e in (0, 1) for a in (0, 1) for b in (0, 1)]
        records = list(pool.map(run, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    rows, windows, days, fills = outcomes(jobs, records)
    early = [
        [i, SPEC["起点"][j // 2], j % 2, *MODES[i], *r]
        for i, group in train_set.items()
        for j, r in enumerate(group)
    ]
    tables = [
        ("accounts.csv", KEYS + PARAMS + HEAD + CHANGE, rows),
        ("windows.csv", KEYS[:4] + ["开始"] + HEAD, windows),
        ("training.csv", ["编号", "起点", "环境"] + PARAMS + HEAD, early),
        ("ranking.csv", ["编号", "家族", "改善次数", "最大风险增加", "最小净时薪变化"], ranks),
    ]
    for file, header, table in tables:
        require(all(len(v) == len(header) for v in table), "宽度不符")
        write_csv(OUTPUT / file, header, table)
    np.savez_compressed(OUTPUT / "days.npz", **days)
    np.savez_compressed(OUTPUT / "fills.npz", **fills)
    files = {
        k: digest(OUTPUT / k)
        for k in ("accounts.csv", "windows.csv", "training.csv", "ranking.csv", "days.npz", "fills.npz")
    }
    ix = len(KEYS) + len(PARAMS)
    frozen(
        OUTPUT / "proof.json",
        {
            **meta,
            "files": files,
            "primary": primary,
            "selected": finalists,
            "candidates": len(MODES),
            "survived": sum(len(group) == 4 for group in train_set.values()),
            "passed": sum(r[5 + 21] for r in windows),
            "long": sum(r[ix + 21] for r in rows),
            "prep": ready - t,
            "screen": picked - ready,
            "elapsed": time.monotonic() - t,
        },
    )
    print("完成", len(early), len(rows), len(windows), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
