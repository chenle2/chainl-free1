from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_conditional_fills import (
    COLS,
    CONFIGS,
    DATE,
    HEAD,
    INPUTS,
    ROLL,
    STARTS,
    conditions,
    fresh,
    indexes,
    score_month,
    score_short,
    startup,
)
from pilot_opposing_pressure import OUTPUT as PRIOR
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.reentry_budget import budget_session
from sim.regime_observation import digest

OUTPUT = HOME / "reentry-loss-room-230"
PLAN = OUTPUT.with_suffix(".json")
KEY = "eaf79def3ea94449f43ae8825891b6dae294e32f19fb03946d19d81917d05da2"
SPEC = read(PLAN)["design"]
EVENTS = {}
MASK = {}
OLD = {}
SHORT = {}
FULL = {}
TRADES = {}


def load_controls():
    startup()
    for row in tab(PRIOR / "accounts.csv").itertuples():
        if not row.模式:
            OLD[row.环境, row.剔除, row.名单, row.起始月] = row
    with np.load(PRIOR / "windows.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["starts"], np.array([v[:2] for v in ROLL]))
        series = f["grid"]
        for n, (e, b, m) in enumerate(f["jobs"]):
            if not m:
                SHORT[int(e), int(b)] = series[n]
    with (
        np.load(PRIOR / "samples.npz", allow_pickle=False) as f,
        np.load(PRIOR / "trades.npz", allow_pickle=False) as trace,
    ):
        series = f["ledger"]
        for n, (e, b, m, a) in enumerate(f["jobs"]):
            if not m:
                FULL[int(e), int(b), int(a)] = series[n]
                TRADES[int(e), int(b), int(a)] = trace[f"{e}-{b}-0-{a}"]


def budget_account(cfg, active, selection, alt, a, b, parts, record):
    n = (b - a) // 24
    capital = cfg[0]
    state, ledger, log = fresh(capital, n, record)
    start = CONFIGS[alt][a]
    offset = (start + SPEC["偏移"]) // 86400
    left = int(np.searchsorted(DATE[alt], start))
    permission = active[alt][left : left + n]
    rule, period = SPEC["模式"][selection]
    require(len(permission) == n and DATE[alt][left] == start, "回放时点不对应")
    trace = np.zeros((48 * n if record else 0, 18))
    serial = 0
    decision = np.zeros((n, 4), dtype=np.int64)
    flag = 0
    failure = -1
    for key, i, j in parts:
        inputs = INPUTS[int(cfg[8]), 200, key]
        flag, h, m, serial = budget_session(
            *inputs,
            cfg,
            i,
            j,
            state,
            offset,
            ledger,
            permission,
            SPEC["隔夜"],
            rule,
            period,
            log,
            decision,
            trace,
            serial,
        )
        if flag:
            failure = int(inputs[0][h] + 60 * m)
            break
    require(
        not ledger[~permission, 5].any() and decision[:, 1].sum() == decision[:, 2:].sum(),
        "暂停日或缩量次数异常",
    )
    fills = None
    if record:
        fills = log[log[:, 0] > 0] if flag else indexes(log, ledger)
        require(serial == decision[:, 0].sum(), "重开记录数量不符")
        events = trace[:serial]
        require(
            not np.any(events[:, 7] > events[:, 6] + 1e-6) and not np.any(events[:, 8] > events[:, 7] + 1e-6),
            "超过原始委托或调整委托",
        )
        if rule not in (2, 3):
            require(np.all(events[:, 9] * events[:, 17] <= events[:, 16] + 1e-6), "重开实际名义超预算")
        if rule not in (0, 8):
            age = events[:, 0] - events[:, 3]
            require(
                (age >= 0).all() and (age < period * 3600).all() and (events[:, 3] > 0).all(),
                "错误的冷却时间",
            )
    return flag, failure, ledger, state, fills, decision.sum(0), trace[:serial]


def run(job):
    e, ban, mode = job
    cfg, active = conditions((e, SPEC["维持率"], ban, SPEC["候选"], SPEC["隔夜"], SPEC["复投"], 0))
    require(
        cfg[0] == SPEC["本金"]
        and cfg[1] == SPEC["杠杆"]
        and cfg[2] == SPEC["名义"]
        and cfg[8] == SPEC["入场"][e],
        "账户参数变化",
    )
    events = {}
    records = []
    samples = []
    trades = {}
    for alt, label, a, b, parts, months in STARTS:
        full = label == "全程"
        code, stamp, ledger, state, trace, decision, actions = budget_account(
            cfg, active, mode, alt, a, b, parts, full
        )
        metrics, success = score_month(CONFIGS[alt][a], code, stamp, ledger, state, months)
        if not mode:
            old = OLD[e, ban, alt, label]
            require(
                code == old.状态
                and metrics[2] == old.结清天数
                and metrics[33] == old.最长双达标
                and abs(old.已结净额 - metrics[5]) < 1e-6,
                "原账户未复现",
            )
            if full:
                np.testing.assert_array_equal(ledger, FULL[e, ban, alt])
                np.testing.assert_array_equal(trace, TRADES[e, ban, alt])
        records.append([*job, alt, label, *metrics, *decision])
        if full:
            events["-".join(map(str, (*job, alt)))] = actions
            samples.append(([*job, alt], ledger))
            trades["-".join(map(str, (*job, alt)))] = trace
        if success:
            folder = OUTPUT / "qualified"
            folder.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(folder / ("-".join(map(str, (*job, alt, label))) + ".npz"), ledger=ledger)
    grid = np.empty((len(ROLL), len(COLS) + 4))
    for i, (_, alt, a, b, parts) in enumerate(ROLL):
        code, stamp, ledger, state, _, _, _ = budget_account(cfg, active, mode, alt, a, b, parts, False)
        grid[i] = score_short(code, stamp, ledger, state)
    if not mode:
        np.testing.assert_array_equal(grid, SHORT[e, ban])
    return records, samples, trades, grid, events


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "实验资料变动",
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/reentry_budget.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "结果变化",
        )
        return
    load_controls()
    loaded = time.monotonic()
    jobs = [(e, b, i) for e in SPEC["环境"] for b in (0, 1) for i in range(len(SPEC["模式"]))]
    run(jobs[0])
    ready = time.monotonic()
    print("已核对逐笔基准", len(jobs), ready - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results = list(pool.map(run, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    records = [v for result in results for v in result[0]]
    samples = [v for result in results for v in result[1]]
    trades = {k: v for result in results for k, v in result[2].items()}
    actions = {k: v for r in results for k, v in r[4].items()}
    grid = np.stack([result[3] for result in results])
    head = (
        ["环境", "剔除", "模式", "名单", "起始月"]
        + HEAD
        + ["后续笔数", "后续金额", "新增首单", "预算收紧", "重试", "匹配", "缩量", "缩后成交", "缩后无成交"]
    )
    require(
        len(records) == len(jobs) * len(STARTS) and all(len(v) == len(head) for v in records),
        "账户汇总字段不符",
    )
    write_csv(OUTPUT / "accounts.csv", head, records)
    np.savez_compressed(OUTPUT / "actions.npz", **actions)
    np.savez_compressed(
        OUTPUT / "windows.npz", grid=grid, jobs=np.array(jobs), starts=np.array([r[:2] for r in ROLL])
    )
    np.savez_compressed(
        OUTPUT / "samples.npz",
        ledger=np.stack([r[1] for r in samples]),
        jobs=np.array([r[0] for r in samples]),
    )
    np.savez_compressed(OUTPUT / "trades.npz", **trades)
    files = {
        name: digest(OUTPUT / name)
        for name in (
            "actions.npz",
            "accounts.csv",
            "windows.npz",
            "samples.npz",
            "trades.npz",
        )
    }
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "qualified").glob("*.npz")})
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "passed": int(grid[:, :, -2].sum()),
            "prepare": loaded - t,
            "baseline": ready - loaded,
            "elapsed": time.monotonic() - t,
        },
    )
    print("完成", len(records), grid.shape, int(grid[:, :, -2].sum()), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
