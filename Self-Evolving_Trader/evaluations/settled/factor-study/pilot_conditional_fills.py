from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_fill_recheck import (
    CAPITAL,
    COLS,
    CONFIGS,
    DATE,
    GOAL,
    HEAD,
    INPUTS,
    ROLL,
    STARTS,
    conditions,
    fresh,
    indexes,
    summary,
)
from pilot_fill_recheck import OUTPUT as OLD
from pilot_sparse_account import LONG, SHORT, TRADES, prepare
from pressure_audit import HOME, tab

from sim.conditional_fills import run_session
from sim.continuous_cash import score_days
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.overnight_cash import reconcile
from sim.rate_audit import write_csv
from sim.realized_days import streak
from sim.regime_observation import digest

OUTPUT = HOME / "retry-conditions-220"
PLAN = OUTPUT.with_suffix(".json")
KEY = "3ad38862ac35d4e8276047bbbcca4fe412a36d9a20d2a4d36df24d59e19eb4eb"
SPEC = read(PLAN)["design"]
CONTROL = {}


def startup():
    prepare()
    for row in tab(OLD / "accounts.csv").itertuples():
        CONTROL[
            row.环境, row.维护率, row.剔除, row.候选, row.隔夜规则, row.复投, row.补单, row.名单, row.起始月
        ] = row


def profile(cfg, hold, execution, n):
    return np.tile(np.asarray([hold, *execution, cfg[2], cfg[3], cfg[5], cfg[7]], float), (n, 1))


def replay(cfg, active, policies, alt, a, b, scope, record):
    n = (b - a) // 24
    state, ledger, log = fresh(CAPITAL, n, record)
    origin = (CONFIGS[alt][a] + 28800) // 86400
    first = int(np.searchsorted(DATE[alt], CONFIGS[alt][a]))
    take = active[alt][first : first + n]
    policy = policies[alt][first : first + n]
    stats = np.zeros((n, 2), dtype=np.int64)
    require(len(take) == len(policy) == n and int(DATE[alt][first]) == CONFIGS[alt][a], "窗口范围变化")
    for key, left, right in scope:
        sources = INPUTS[int(cfg[8]), 200, key]
        code, h, m = run_session(*sources, cfg, left, right, state, origin, ledger, take, policy, log, stats)
        if code:
            return (
                code,
                int(sources[0][h] + m * 60),
                ledger,
                state,
                log[log[:, 0] > 0] if record else None,
                stats,
            )
    require(
        not ledger[~take, 5].any()
        and abs(ledger[:, 13].sum() - ledger[:, 19].sum()) < 1e-6
        and not ledger[-1, 20],
        "空仓策略或期末余额有误",
    )
    return 0, -1, ledger, state, indexes(log, ledger) if record else None, stats


def score_month(t, flag, failed, ledger, state, months):
    metrics = score_days(t, ledger, state, CAPITAL, flag, failed, GOAL, months)
    extra = reconcile(ledger[:, :23], CAPITAL, GOAL, not flag)
    test = (ledger[:, 13] >= GOAL) & (ledger[:, 19] >= GOAL)
    count = int(sum(test[left:right].all() for left, right in months)) if not flag else 0
    active = ledger[np.isfinite(ledger[:, 11]), 11]
    totals = [*metrics, *extra, count, float(active.min()) if len(active) else None, *ledger[:, 23:].sum(0)]
    return totals, extra[2] or count


def score_short(flag, failed, ledger, state):
    actual = summary(ledger, flag, failed, state[4])
    ok = (ledger[:, 1] > 0) & (ledger[:, 13] >= GOAL) & (ledger[:, 19] >= GOAL)
    length, _ = streak(ok)
    return [*actual, ok.sum(), length, int(not flag and length == 30), (ledger[:, 20] > 0).sum()]


def run(job):
    cfg, active = conditions(job)
    mode = job[-1]
    policies = {a: profile(cfg, job[4], SPEC["规则"][mode], len(DATE[a])) for a in (0, 1)}
    rows = []
    samples = []
    values = {}
    for alt, label, a, b, parts, months in STARTS:
        detailed = label == "全程"
        status, when, ledger, state, traces, observed = replay(
            cfg, active, policies, alt, a, b, parts, detailed
        )
        totals, passes = score_month(CONFIGS[alt][a], status, when, ledger, state, months)
        if mode <= 5:
            before = CONTROL[(*job, alt, label)]
            require(
                before.状态 == status
                and before.结清天数 == totals[2]
                and before.最长双达标 == totals[33]
                and abs(before.已结净额 - totals[5]) < 1e-6,
                "完整重启基准不符",
            )
        rows.append([*job, alt, label, *totals, *observed.sum(0)])
        if detailed:
            key = (*job, alt)
            tag = "-".join(map(str, key))
            samples.append((key, ledger))
            values[tag] = traces
            if mode <= 5:
                np.testing.assert_array_equal(ledger, LONG[key])
                np.testing.assert_array_equal(traces, TRADES[tag])
        if passes:
            folder = OUTPUT / "qualified"
            folder.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(folder / ("-".join(map(str, (*job, alt, label))) + ".npz"), ledger=ledger)
    windows = np.empty((len(ROLL), len(COLS) + 4))
    for i, (_, alt, a, b, parts) in enumerate(ROLL):
        status, when, ledger, state, _, _ = replay(cfg, active, policies, alt, a, b, parts, False)
        windows[i] = score_short(status, when, ledger, state)
    if mode <= 5:
        np.testing.assert_array_equal(windows, SHORT[job])
    return rows, samples, values, windows


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "输入依据变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/conditional_fills.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        known = read(proof)
        require(
            all(known[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in known["files"].items()),
            "归档变化",
        )
        return
    startup()
    jobs = [
        (e, 0.05, b, 1, 2, 0.25, i) for e in SPEC["环境"] for b in (0, 1) for i in range(len(SPEC["规则"]))
    ]
    run(jobs[3])
    start = time.monotonic()
    print("相同交易对照校验", len(jobs), start - t, flush=True)
    with ProcessPoolExecutor(max_workers=min(len(jobs), workers), mp_context=get_context("fork")) as pool:
        output = list(pool.map(run, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    header = (
        ["环境", "维护率", "剔除", "候选", "隔夜规则", "复投", "补单", "名单", "起始月"]
        + HEAD
        + ["后续笔数", "后续金额", "新增首单", "预算收紧", "重试", "检查", "暂缓"]
    )
    rows = [row for batch in output for row in batch[0]]
    require(
        all(len(row) == len(header) for row in rows) and len(rows) == len(jobs) * len(STARTS), "重启记录错误"
    )
    write_csv(OUTPUT / "accounts.csv", header, rows)
    held = [item for r in output for item in r[1]]
    trades = {k: v for r in output for k, v in r[2].items()}
    np.savez_compressed(
        OUTPUT / "examples.npz", jobs=np.asarray([r[0] for r in held]), ledger=np.stack([r[1] for r in held])
    )
    np.savez_compressed(OUTPUT / "fills.npz", **trades)
    grid = np.stack([r[3] for r in output])
    require(grid.shape == (len(jobs), len(ROLL), len(COLS) + 4), "月度索引遗漏")
    np.savez_compressed(
        OUTPUT / "windows.npz", jobs=np.asarray(jobs), starts=np.asarray([r[:2] for r in ROLL]), grid=grid
    )
    files = {k: digest(OUTPUT / k) for k in ("accounts.csv", "examples.npz", "fills.npz", "windows.npz")}
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "qualified").glob("*.npz")})
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "n": len(rows),
            "passed": int(grid[:, :, -2].sum()),
            "prep": start - t,
            "run": time.monotonic() - start,
        },
    )
    print("完整时段", len(rows), grid.shape, int(grid[:, :, -2].sum()), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
