from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import YEARS
from pilot_cash_rolling import COLS, summary
from pilot_cash_rolling import OUTPUT as PRIOR
from pilot_leveraged_calendar import CALENDAR, CONFIGS, INPUTS, parameters, summarize
from pilot_leveraged_calendar import OUTPUT as ORIGINAL
from pilot_minute_archive import OUTPUT as CACHE
from pilot_minute_archive import load_verified
from pressure_audit import HOME, tab

from sim.calendar_windows import pieces
from sim.exposure_signal import measurements, percentiles, schedules
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.leveraged_day import simulate
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.slot_cost import without

OUTPUT = HOME / "exposure-regime-176"
PLAN = OUTPUT.with_suffix(".json")
KEY = "c1e2b9fc616325d612716c137b4726cd208fac94960d086fc0b8071d17c7e028"
SPEC = read(PLAN)["design"]
DAILY = {}
BY_DAY = {}
ROUTES = {}
PORTIONS = {}
CAL = []
START = []
RAW = {}
CONTROL = {}
BASELINE = {}
EXPECTED = []


def prepare():
    global EXPECTED
    blocks = load_verified(read(PLAN)["inputs"][str(CACHE / "proof.json")], 4)
    offset = SPEC["日期偏移"]
    for k, entry in blocks.items():
        for delay in (15, 18):
            base = INPUTS[delay, 0, k]
            ROUTES[k, delay, 0] = base
            removed = without(base[6], entry["symbols"], SPEC["剔除"])
            ROUTES[k, delay, 1] = (*base[:6], removed, base[7])
    for alt in (0, 1):
        keys = (*YEARS[1:4], (2026, alt))
        lengths = [len(blocks[k]["clock"]) for k in keys]
        stamps = CONFIGS[alt]
        prices = np.concatenate([blocks[k]["tape"][:, -1, :, 0] for k in keys])
        names = np.concatenate([blocks[k]["symbols"] for k in keys])
        anchors = np.flatnonzero((stamps + offset) % 86400 == 0)
        anchors = anchors[anchors + 24 <= len(stamps)]
        metrics = measurements(prices, names, anchors, SPEC["最少币数"])
        ranks = percentiles(metrics, SPEC["回看"], SPEC["最少日数"])
        levels = schedules(ranks, SPEC["杠杆"])
        for index in [125, len(anchors) // 2, len(anchors) - 4]:
            stop = anchors[index] + 1
            old = measurements(prices[:stop], names[:stop], anchors[: index + 1], SPEC["最少币数"])
            current = percentiles(old, SPEC["回看"], SPEC["最少日数"])
            np.testing.assert_array_equal(current, ranks[: index + 1])
            np.testing.assert_array_equal(schedules(current, SPEC["杠杆"]), levels[:, : index + 1])
        DAILY[alt] = levels
        RAW[alt] = (stamps[anchors], metrics, ranks)
        for i, a in enumerate(anchors):
            BY_DAY[alt, int(stamps[a])] = i
            PORTIONS[alt, i] = [(keys[j], first, last) for j, first, last in pieces(lengths, a, a + 24)]
        for label, a, b in CALENDAR[alt]:
            if alt and label < "2026-01":
                continue
            start = int(stamps[a])
            CAL.append((alt, label, start, BY_DAY[alt, start], int((b - a) // 24)))
    with np.load(PRIOR / "windows.npz", allow_pickle=False) as prior:
        starts, jobs, grid = (prior[k] for k in ("starts", "jobs", "grid"))
        for t, alt in starts:
            START.append((int(alt), int(t), BY_DAY[alt, t]))
        for j, (arm, env, lev, mode, mm, cut) in enumerate(jobs):
            if arm == 0 and mode == SPEC["资金规则"] and cut == SPEC["保护"] and lev in SPEC["杠杆"]:
                BASELINE[int(env), float(mm), SPEC["杠杆"].index(lev), 0] = grid[j].copy()
    prior = tab(ORIGINAL / "months.csv")
    with np.load(ORIGINAL / "daily.npz", allow_pickle=False) as prior_days:
        ledgers = prior_days["ledger"]
        for j, v in enumerate(prior.itertuples()):
            if (
                v.策略 == 0
                and v.资金规则 == SPEC["资金规则"]
                and v.止损比例 == SPEC["保护"]
                and v.逐仓倍数 in SPEC["杠杆"]
            ):
                ident = (v.环境, v.维护率, SPEC["杠杆"].index(v.逐仓倍数), 0)
                CONTROL[ident, v.名单, v.月份] = (v.状态, ledgers[j, : int(v.天数)].copy())
    require(
        len(START) == 1782 and len(CAL) == 57 and len(BASELINE) == 16 and len(CONTROL) == 912, "控制记录不足"
    )
    EXPECTED = list(prior.columns[8:])


def configurations(env, mm):
    values = {}
    for leverage in SPEC["杠杆"]:
        for effective in SPEC["杠杆"]:
            if effective > leverage:
                continue
            cfg = parameters(env, leverage, SPEC["资金规则"], mm, SPEC["保护"])
            cfg[2] = parameters(env, effective, SPEC["资金规则"], mm, SPEC["保护"])[2]
            values[leverage, effective] = cfg
    return values


def evaluate(job, choices, alt, start, index, width):
    _, _, mode, exclude = job
    levels = DAILY[alt][mode]
    origin = (start + SPEC["日期偏移"]) // 86400
    capital = SPEC["本金"]
    state = np.array([capital, capital, 0.0, capital, 0.0])
    days = np.zeros((width, 17))
    days[:, 11] = np.inf
    for k in range(index, index + width):
        cfg = choices[tuple(levels[k])]
        for key, a, b in PORTIONS[alt, k]:
            args = ROUTES[key, int(cfg[8]), exclude]
            flag, h, m = simulate(*args, cfg, a, b, state, origin, days)
            if flag:
                return flag, int(args[0][h] + m * 60), days, state
    require((days[:, 1] > 0).all() and abs(state[0] - capital - days[:, 13].sum()) < 1e-6, "现金不守恒")
    return 0, -1, days, state


def batch(job):
    env, mm, _, _ = job
    choices = configurations(env, mm)
    monthly = []
    matrix = []
    for alt, label, t, a, width in CAL:
        flag, failure, days, state = evaluate(job, choices, alt, t, a, width)
        if job in BASELINE:
            original, ledger = CONTROL[job, alt, label]
            require(original == flag, "基准退出状态有误")
            np.testing.assert_array_equal(days, ledger)
        monthly.append([*job, alt, label, *summarize(t, days, state, flag, failure)])
        matrix.append(np.pad(days, ((0, 31 - len(days)), (0, 0)), constant_values=np.nan))
    rolling = np.empty((len(START), len(COLS)))
    for i, (alt, t, a) in enumerate(START):
        flag, failure, days, state = evaluate(job, choices, alt, t, a, SPEC["窗口"])
        rolling[i] = summary(days, flag, failure, state[4])
    if job in BASELINE:
        np.testing.assert_array_equal(rolling, BASELINE[job])
    return monthly, np.stack(matrix), rolling


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "研究依据发生变化",
    )
    proof = OUTPUT / "proof.json"
    cert = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/exposure_signal.py"))}
    if proof.is_file():
        old = read(proof)
        require(
            all(old[k] == v for k, v in cert.items())
            and all(digest(OUTPUT / f) == v for f, v in old["files"].items()),
            "归档变化",
        )
        print("验收通过")
        return
    prepare()
    jobs = [
        (e, m, i, b)
        for e in SPEC["环境"]
        for m in SPEC["维护率"]
        for i in range(len(SPEC["策略"]))
        for b in (0, 1)
        if not b or i in SPEC["除币核对"]
    ]
    batch(jobs[0])
    start2 = time.monotonic()
    print("已载入", len(jobs), start2 - start, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        material = list(pool.map(batch, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    rows = [row for part, _, _ in material for row in part]
    header = ["环境", "维护率", "策略", "剔除", "名单", "月份", *EXPECTED]
    require(len(rows) == len(jobs) * 57 and all(len(r) == len(header) for r in rows), "月份统计不全")
    write_csv(OUTPUT / "months.csv", header, rows)
    md = np.concatenate([v for _, v, _ in material])
    rd = np.stack([v for _, _, v in material])
    np.savez_compressed(
        OUTPUT / "outcomes.npz",
        daily=md,
        rolling=rd,
        jobs=np.asarray(jobs),
        starts=np.asarray([[t, alt] for alt, t, _ in START]),
        levels=np.stack(list(DAILY.values())),
        clock=np.stack([RAW[a][0] for a in (0, 1)]),
        signals=np.stack([RAW[a][1] for a in (0, 1)]),
        ranks=np.stack([RAW[a][2] for a in (0, 1)]),
    )
    files = {k: digest(OUTPUT / k) for k in ("months.csv", "outcomes.npz")}
    counts = {k: int((rd[:, :, 0] == k).sum()) for k in range(4)}
    frozen(
        proof,
        {
            **cert,
            "files": files,
            "columns": COLS,
            "jobs": len(jobs),
            "sets": len(START),
            "matched": len(BASELINE),
            "status": counts,
            "passed": int(rd[:, :, -1].sum()),
            "prepare": start2 - start,
            "replay": time.monotonic() - start2,
        },
    )
    print(
        "控制组",
        len(BASELINE),
        "滚动起点",
        rd.shape,
        counts,
        "通过",
        int(rd[:, :, -1].sum()),
        "总时长",
        time.monotonic() - start,
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
