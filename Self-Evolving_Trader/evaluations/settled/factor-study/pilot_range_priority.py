from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import DATA, YEARS, portion
from pilot_leveraged_calendar import (
    CALENDAR,
    CONFIGS,
    INPUTS,
    SPANS,
    parameters,
    setup,
    summarize,
)
from pilot_leveraged_calendar import OUTPUT as ORIGINAL
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.leveraged_day import simulate
from sim.range_selection import choose, prior_movement
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "range-priority-173"
PLAN = OUTPUT.with_suffix(".json")
KEY = "1be70690cb54e9cb23585f30a2d300ec5401228bfb7a4acb846207dbe602cc4a"
SPEC = read(PLAN)["design"]
TARGETS = {}
KNOWN = {}


def inputs():
    for v in tab(ORIGINAL / "months.csv").itertuples():
        if v.策略 == 0 and v.资金规则 == SPEC["资金规则"]:
            KNOWN[v.环境, v.逐仓倍数, v.维护率, v.止损比例, v.名单, v.月份] = (v.状态, v.结算收益, v.最长连续)
    setup()
    for key in YEARS[1:]:
        args = portion(key, 0, 12)
        traces = []
        for a, b in args[1]:
            values = args[4][a:b, -1, :, 0], args[6][a:b], args[3][a:b, :, 5] > 0, args[7][a:b] > 0
            signals = prior_movement(*values, SPEC["权重"], SPEC["持续"])
            mid = (b - a) // 2
            prefix = prior_movement(*(v[:mid] for v in values), SPEC["权重"], SPEC["持续"])
            np.testing.assert_array_equal(signals.candidates[:mid], prefix.candidates)
            traces.append(signals)
        for delay in (15, 18):
            original = INPUTS[delay, 0, key][6]
            for mode in range(len(SPEC["政策"])):
                targets = np.concatenate(
                    [
                        choose(original[a:b], args[6][a:b], s, mode)
                        for (a, b), s in zip(args[1], traces, strict=True)
                    ]
                )
                TARGETS[key, delay, mode, 0] = targets
                denied = np.zeros_like(targets, dtype=bool)
                i, j = np.nonzero(targets)
                denied[i, j] = DATA[key].symbols[i, abs(targets[i, j]) - 1] == SPEC["剔除"]
                TARGETS[key, delay, mode, 1] = np.where(denied, 0, targets)


def period(cfg, arm, exclusion, alt, first, last, segments):
    start = SPEC["资金"]
    origin = (CONFIGS[alt][first] + 28800) // 86400
    state = np.array([start, start, 0.0, start, 0.0])
    require((last - first) % 24 == 0, "日界异常")
    days = np.zeros(((last - first) // 24, 17))
    days[:, 11] = np.inf
    result = 0
    fail = -1
    for key, a, b in segments:
        full = INPUTS[int(cfg[8]), 0, key]
        chosen = TARGETS[key, int(cfg[8]), arm, exclusion]
        result, h, m = simulate(*full[:6], chosen, full[7], cfg, a, b, state, origin, days)
        if result:
            fail = int(full[0][h] + m * 60)
            break
    if not result:
        require((days[:, 1] > 0).all() and abs(days[:, 13].sum() + start - state[0]) < 1e-6, "月度现金不符")
    return result, fail, days, state


def batch(job):
    env, lev, mm, cut, arm, exclusion = job
    cfg = parameters(env, lev, SPEC["资金规则"], mm, cut)
    rows = []
    paths = []
    for variant in (0, 1):
        for label, first, last in CALENDAR[variant]:
            if variant and label < "2026-01":
                continue
            error, t, days, state = period(cfg, arm, exclusion, variant, first, last, SPANS[variant, label])
            summary = summarize(CONFIGS[variant][first], days, state, error, t)
            if not arm and not exclusion:
                flag, total, streak = KNOWN[env, lev, mm, cut, variant, label]
                require(flag == error and streak == summary[9], "对照状态变化")
                if flag == 0:
                    require(abs(total - summary[5]) < 1e-6, "原版账本偏差")
            rows.append([*job, variant, label, *summary])
            paths.append(np.pad(days, ((0, 31 - len(days)), (0, 0)), constant_values=np.nan))
    return rows, np.stack(paths)


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()), "输入变化"
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/range_selection.py"))}
    summary = OUTPUT / "proof.json"
    if summary.exists():
        old = read(summary)
        require(all(old[k] == v for k, v in meta.items()), "算法变化")
        require(all(digest(OUTPUT / f) == h for f, h in old["files"].items()), "结果变化")
        print("已核验", OUTPUT)
        return
    inputs()
    jobs = [
        (e, l, m, c, rule, ban)
        for e in SPEC["执行"]
        for l in SPEC["杠杆"]
        for m in SPEC["维护率"]
        for c in SPEC["止损"]
        for rule in range(len(SPEC["政策"]))
        for ban in (0, 1)
    ]
    batch(jobs[0])
    print("候选广度核对", len(jobs), time.monotonic() - start, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    columns = [
        "环境",
        "逐仓倍数",
        "维护率",
        "止损比例",
        "策略",
        "排除标的",
        "名单",
        "月份",
        *list(tab(ORIGINAL / "months.csv").columns[8:]),
    ]
    rows = [row for v in data for row in v[0]]
    require(len(rows) == len(jobs) * 57 and all(len(r) == len(columns) for r in rows), "样本或字段缺失")
    write_csv(OUTPUT / "months.csv", columns, rows)
    np.savez_compressed(OUTPUT / "daily.npz", ledger=np.concatenate([v[1] for v in data]))
    files = {f: digest(OUTPUT / f) for f in ("months.csv", "daily.npz")}
    frozen(summary, {**meta, "files": files, "elapsed": time.monotonic() - start})
    print("逐月帐户", len(rows), time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
