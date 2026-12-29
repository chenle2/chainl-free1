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
from pilot_leveraged_calendar import (
    CALENDAR,
    CONFIGS,
    INPUTS,
    SPANS,
    one,
    parameters,
    summarize,
)
from pilot_leveraged_calendar import OUTPUT as BASE
from pilot_minute_archive import OUTPUT as CACHE
from pilot_minute_archive import load_verified
from pressure_audit import HOME, tab

from sim.calendar_windows import pieces
from sim.exit_contrast import contrast, outcome
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.slot_cost import without

OUTPUT = HOME / "cash-exit-reserve-180"
PLAN = OUTPUT.with_suffix(".json")
KEY = "09f00647723711b148f4a2b06590b0169b33320440107aee10726368cb583d32"
SPEC = read(PLAN)["design"]
BLOCKS = {}
CAL = []
ROLL = []
MONTHS = {}
REFERENCE = {}
HEAD = []


def prepare(expected):
    BLOCKS.update(load_verified(expected, 4))
    for key, s in BLOCKS.items():
        for delay in (15, 18):
            a = INPUTS[delay, 0, key]
            no = without(a[6], s["symbols"], SPEC["剔除"])
            no.setflags(write=False)
            INPUTS[delay, 10, key] = (*a[:6], no, a[7])
    with np.load(PRIOR / "windows.npz", allow_pickle=False) as original:
        grid = original["grid"]
        for i, (arm, env, lev, mode, mm, cut) in enumerate(original["jobs"]):
            if arm == 0 and mode == SPEC["利润"] and cut == SPEC["止损"]:
                REFERENCE[int(env), int(lev), mm] = grid[i].copy()
        for t, alt in original["starts"]:
            keys = (*YEARS[1:4], (2026, alt))
            lengths = [len(BLOCKS[k]["clock"]) for k in keys]
            a = int(np.searchsorted(CONFIGS[alt], t))
            require(CONFIGS[alt][a] == t, "原起点变化")
            scope = [(keys[k], left, right) for k, left, right in pieces(lengths, a, a + 720)]
            ROLL.append((int(t), int(alt), a, a + 720, scope))
    prior = tab(BASE / "months.csv")
    HEAD.extend(prior.columns[8:])
    for row in prior.itertuples():
        if row.策略 == 0 and row.资金规则 == SPEC["利润"] and row.止损比例 == SPEC["止损"]:
            MONTHS[row.环境, row.逐仓倍数, row.维护率, row.名单, row.月份] = row
    for alt in (0, 1):
        for label, a, b in CALENDAR[alt]:
            if not alt or label >= "2026-01":
                CAL.append((alt, label, a, b, SPANS[alt, label]))
    require(len(ROLL) == 1782 and len(CAL) == 57, "历史时段数量变化")


def config(env, mm, pair, limit):
    lev, nominal = SPEC["倍数及敞口"][pair]
    cfg = parameters(env, lev, SPEC["利润"], mm, SPEC["止损"])
    raw = cfg[2]
    multiple = round(nominal / 0.6)
    cfg[2] = parameters(env, multiple, SPEC["利润"], mm, SPEC["止损"])[2]
    require(abs(cfg[2] - nominal) < 1e-7 and 0 < cfg[2] / lev <= 0.9 + 1e-7, "名义仓位偏差")
    cfg[5] = limit
    return cfg, lev, raw == cfg[2] and limit == 10.1 and lev in (2, 3, 5)


def run(job):
    env, mm, pair, limit, ban = job
    cfg, lev, replay = config(env, mm, pair, limit)
    arm = 10 if ban else 0
    original = replay and not ban
    reports = []
    matrix = []
    for alt, label, a, b, scope in CAL:
        flag, failure, ledger, state = one((a, b), alt, arm, cfg, scope)
        totals = summarize(CONFIGS[alt][a], ledger, state, flag, failure)
        if original:
            ref = MONTHS[env, lev, mm, alt, label]
            require(
                ref.状态 == flag
                and ref.最长连续 == totals[9]
                and (flag or abs(ref.结算收益 - totals[5]) < 1e-6),
                "月度控制组不同",
            )
        reports.append([*job, alt, label, *totals])
        matrix.append(ledger)
    windows = np.empty((len(ROLL), len(COLS)))
    for i, (_, alt, a, b, scope) in enumerate(ROLL):
        flag, fail, ledger, state = one((a, b), alt, arm, cfg, scope)
        windows[i] = summary(ledger, flag, fail, state[4])
    if original:
        np.testing.assert_array_equal(windows, REFERENCE[env, lev, mm])
    return reports, matrix, windows


def changes(jobs, results):
    lookup = {job: i for i, job in enumerate(jobs)}
    for i, job in enumerate(jobs):
        env, mm, pair, _, ban = job
        if mm != 0.05:
            continue
        old = results[lookup[env, mm, pair, 10.1, ban]]
        current = results[i]
        for j, (alt, label, *_) in enumerate(CAL):
            a, b = old[1][j], current[1][j]
            if (a[:, 1] <= 0).any() or (b[:, 1] <= 0).any():
                continue
            first = outcome(a, SPEC["日目标"])
            new = outcome(b, SPEC["日目标"])
            yield [*job, alt, label, *first, *new, *contrast(a, b, SPEC["本金"], SPEC["日目标"])]


def main(workers):
    start = time.monotonic()
    sources = read(PLAN)["inputs"]
    require(digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in sources.items()), "计划依据变化")
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/exit_contrast.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / f) == v for f, v in old["files"].items()),
            "结果变化",
        )
        print("已核验")
        return
    prepare(sources[str(CACHE / "proof.json")])
    jobs = [
        (e, m, i, t, b)
        for e in SPEC["环境"]
        for m in SPEC["维护率"]
        for i in range(len(SPEC["倍数及敞口"]))
        for t in SPEC["结算触发"]
        for b in (0, 1)
        if not b or (m == 0.05 and i in SPEC["剔除配置"] and t in SPEC["剔除门槛"])
    ]
    run(jobs[1])
    launch = time.monotonic()
    print("准备", len(jobs), launch - start, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results = list(pool.map(run, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    header = ["环境", "维护率", "配置", "清仓阈值", "剔除", "名单", "月份"]
    rows = [row for r, _, _ in results for row in r]
    write_csv(OUTPUT / "months.csv", header + HEAD, rows)
    metrics = ["净额", "达标", "最长", "触发", "触发后不足", "最差日", "盘中损失"]
    cols = [kind + n for kind in ["原", "新"] for n in metrics] + [
        "变动天数",
        "新增达标",
        "少达标",
        "原触发后不足天数",
        "新触发后不足天数",
        "改善原不足",
        "净增量",
        "毛增量",
        "手续费增量",
        "资金费增量",
        "新增日收益差",
        "错过日收益差",
        "其他日收益差",
    ]
    paired = list(changes(jobs, results))
    require(all(len(r) == len(header) + len(cols) for r in paired), "配对记录缺项")
    write_csv(OUTPUT / "effects.csv", header + cols, paired)
    grid = np.stack([g for _, _, g in results])
    np.savez_compressed(
        OUTPUT / "windows.npz", jobs=np.array(jobs), starts=np.array([r[:2] for r in ROLL]), grid=grid
    )
    files = {f: digest(OUTPUT / f) for f in ("effects.csv", "months.csv", "windows.npz")}
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "jobs": len(jobs),
            "periods": len(ROLL),
            "passed": int(grid[:, :, -1].sum()),
            "prep": launch - start,
            "evaluate": time.monotonic() - launch,
        },
    )
    print("完成", grid.shape, "达标", int(grid[:, :, -1].sum()), time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
