from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_cash_rolling import COLS, summary
from pilot_cash_router import (
    CONFIGS,
    DATE,
    FIELDS,
    INPUTS,
    ROLL,
    STARTS,
    load_variables,
    routes,
)
from pilot_family_capital import OUTPUT as PREVIOUS
from pressure_audit import HOME, tab

from sim.continuous_cash import score_days
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.overnight_cash import overnight, reconcile
from sim.rate_audit import write_csv
from sim.realized_days import streak
from sim.regime_observation import digest

OUTPUT = HOME / "overnight-ledger-205"
PLAN = OUTPUT.with_suffix(".json")
KEY = "c16af82be17791664fe7538ae5b38e8c2c37f63e857a79f996ca50187e2b3593"
SPEC = read(PLAN)["design"]
CODES = {}
CANDIDATES = []
LONG = {}
PRIOR = {}
SHORT = {}
WALLET = SPEC["初始"]
GOAL = SPEC["日目标"]


def initialize():
    load_variables()
    mapping = {(r.基础, r.编号, r.规则): r.方案 for r in tab(PREVIOUS / "policies.csv").itertuples()}
    CANDIDATES.extend([int(mapping[tuple(k)]) for k in SPEC["候选"]])
    with np.load(PREVIOUS / "policies.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(DATE[0], archive["stamp"])
        for alt in (0, 1):
            for ban in (0, 1):
                CODES[alt, ban] = archive[f"{alt}-{ban}"]
    with np.load(PREVIOUS / "examples.npz", allow_pickle=False) as examples:
        matrix = examples["ledger"]
        for ix, job in enumerate(examples["jobs"]):
            if job[4] in CANDIDATES:
                LONG[tuple(job)] = matrix[ix].copy()
    with np.load(PREVIOUS / "windows.npz", allow_pickle=False) as checks:
        np.testing.assert_array_equal(checks["starts"], np.asarray([r[:2] for r in ROLL]))
        grid = checks["grid"]
        for ix, job in enumerate(checks["jobs"]):
            if job[4] in CANDIDATES:
                SHORT[tuple(job)] = grid[ix].copy()
    for row in tab(PREVIOUS / "accounts.csv").itertuples():
        if row.方案 in CANDIDATES:
            PRIOR[row.环境, row.维护率, row.剔除, row.日损模式, row.方案, row.名单, row.起始月] = row


def run_account(settings, active, mode, alt, a, b, scope, record):
    first = (int(CONFIGS[alt][a]) + SPEC["偏移"]) // 86400
    n = (b - a) // 24
    require(n * 24 == b - a, "区间没有按日对齐")
    state = np.array([WALLET, WALLET, 0.0, WALLET, 0.0, WALLET, WALLET, 0.0])
    days = np.zeros((n, 23))
    days[:, 11] = np.inf
    slot = int(np.searchsorted(DATE[alt], CONFIGS[alt][a]))
    enabled = active[alt][slot : slot + n]
    timeline = np.zeros((n * 96, 10)) if record else np.empty((0, 10))
    fail = -1
    for key, left, right in scope:
        data = INPUTS[int(settings[8]), 200, key]
        status, h, minute = overnight(
            *data, settings, left, right, state, first, days, enabled, mode, timeline
        )
        if status:
            fail = int(data[0][h] + minute * 60)
            break
    require(not days[~enabled, 5].any(), "暂停日意外开仓")
    if record:
        timeline = timeline[timeline[:, 0] > 0]
        if not status:
            require(len(timeline) == int(days[:, 5].sum() + days[:, 6].sum()), "成交笔数有误")
            require(
                abs(timeline[:, 5].sum() - days[:, 2].sum()) < 1e-6
                and abs(timeline[:, 4].sum() - days[:, 3].sum()) < 1e-6,
                "逐笔毛额与费用不符",
            )
    return status, fail, days, state, timeline


def evaluate(job):
    env, mm, ban, number, mode = job
    candidate = CANDIDATES[number]
    control = env, mm, ban, 1, candidate
    cfg = routes(*control, CODES)
    active = {v: CODES[v, ban][candidate] >= 0 for v in (0, 1)}
    rows = []
    books = []
    transactions = {}
    for alt, label, a, b, scope, months in STARTS:
        full = label == "全程"
        status, issue, days, state, audit = run_account(cfg, active, mode, alt, a, b, scope, full)
        extra = reconcile(days, WALLET, GOAL, status == 0)
        counted = (days[:, 13] >= GOAL) & (days[:, 19] >= GOAL)
        passed = int(sum((counted[left:right]).all() for left, right in months)) if not status else 0
        scores = score_days(CONFIGS[alt][a], days, state, WALLET, status, issue, GOAL, months)
        if mode == 0 and mm == 0.05:
            ref = PRIOR[(*control, alt, label)]
            require(
                ref.状态 == status and ref.达标日 == scores[14] and abs(ref.已结净额 - scores[5]) < 1e-6,
                "日内控制账户变化",
            )
            if full:
                np.testing.assert_allclose(days[:, :17], LONG[(*control, alt)], rtol=0, atol=1e-7)
        rows.append([*job, alt, label, *scores, *extra, passed])
        if full:
            books.append(days)
            transactions["-".join(map(str, (*job, alt)))] = audit
        if extra[2] or passed:
            folder = OUTPUT / "qualified"
            folder.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(folder / ("-".join(map(str, (*job, alt, label))) + ".npz"), ledger=days)
    rolling = np.empty((len(ROLL), len(COLS) + 4))
    for i, (_, alt, a, b, scope) in enumerate(ROLL):
        status, issue, days, state, _ = run_account(cfg, active, mode, alt, a, b, scope, False)
        values = summary(days, status, issue, state[4])
        confirmed = (days[:, 1] > 0) & (days[:, 13] >= GOAL) & (days[:, 19] >= GOAL)
        maximum, _ = streak(confirmed)
        rolling[i] = [
            *values,
            confirmed.sum(),
            maximum,
            int(status == 0 and maximum == 30),
            (days[:, 20] > 0).sum(),
        ]
        if not status:
            require(
                abs(days[:, 13].sum() - days[:, 19].sum()) < 1e-6 and days[-1, 20] == 0, "30天资金与权益偏差"
            )
    if mode == 0 and mm == 0.05:
        np.testing.assert_allclose(rolling[:, : len(COLS)], SHORT[control], rtol=0, atol=1e-6, equal_nan=True)
    return rows, np.stack(books), transactions, rolling


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "预登记输入变化",
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/overnight_cash.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "归档变化",
        )
        return
    initialize()
    jobs = [
        (e, m, b, i, k)
        for e in SPEC["环境"]
        for m in SPEC["维护率"]
        for b in (0, 1)
        for i in range(len(CANDIDATES))
        for k in range(len(SPEC["时段"]))
    ]
    evaluate(jobs[0])
    ready = time.monotonic()
    print("逐日逐笔基准核对完成", len(jobs), ready - start, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        runs = list(pool.map(evaluate, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    rows = [r for v in runs for r in v[0]]
    header = (
        ["环境", "维护率", "剔除", "候选", "隔夜规则", "名单", "起始月"]
        + FIELDS
        + ["双达标日", "最长双达标", "双达标30", "隔夜天数", "最差净值日", "仅现金达标", "双达标月"]
    )
    require(
        len(rows) == len(STARTS) * len(jobs) and all(len(r) == len(header) for r in rows), "汇总字段不匹配"
    )
    write_csv(OUTPUT / "accounts.csv", header, rows)
    grid = np.stack([v[3] for v in runs])
    require(grid.shape == (len(jobs), len(ROLL), len(COLS) + 4), "滚动索引有误")
    np.savez_compressed(
        OUTPUT / "windows.npz", jobs=np.asarray(jobs), grid=grid, starts=np.asarray([r[:2] for r in ROLL])
    )
    np.savez_compressed(OUTPUT / "days.npz", jobs=np.asarray(jobs), ledger=np.stack([v[1] for v in runs]))
    np.savez_compressed(OUTPUT / "fills.npz", **{k: r for v in runs for k, r in v[2].items()})
    files = {k: digest(OUTPUT / k) for k in ("windows.npz", "accounts.csv", "days.npz", "fills.npz")}
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "qualified").glob("*.npz")})
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "accounts": len(rows),
            "matched": len(SHORT),
            "passed": int(grid[:, :, -2].sum()),
            "prep": ready - start,
            "total": time.monotonic() - start,
        },
    )
    print(
        "已复现窗口",
        len(SHORT) * len(ROLL),
        "现金与权益通过",
        int(grid[:, :, -2].sum()),
        time.monotonic() - start,
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
