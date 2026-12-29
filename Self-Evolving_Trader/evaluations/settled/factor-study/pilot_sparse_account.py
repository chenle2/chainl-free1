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
    INPUTS,
    ROLL,
    STARTS,
    conditions,
    fresh,
    indexes,
    initialize,
    jobs,
    primary,
    simulate,
    summary,
)
from pilot_fill_recheck import OUTPUT as ORIGINAL
from pilot_fill_recheck import SPEC as STUDY
from pressure_audit import HOME

from sim.continuous_cash import score_days
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.overnight_cash import reconcile
from sim.rate_audit import write_csv
from sim.realized_days import streak
from sim.regime_observation import digest
from sim.sparse_account import empty_days, sparse

OUTPUT = HOME / "sparse-account-217"
PLAN = OUTPUT.with_suffix(".json")
KEY = "66f9bdfbba2bf4ed9532271880a082a303f8f4ef34c09e6c33790afecf0f7a33"
SPEC = read(PLAN)["design"]
TRADES = {}
LONG = {}
SHORT = {}


def prepare():
    initialize()
    with np.load(ORIGINAL / "fills.npz", allow_pickle=False) as f:
        TRADES.update({k: f[k] for k in f.files})
    with np.load(ORIGINAL / "examples.npz", allow_pickle=False) as f:
        days = f["ledger"]
        for i, k in enumerate(f["jobs"]):
            LONG[tuple(k)] = days[i]
    with np.load(ORIGINAL / "windows.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["starts"], np.array([r[:2] for r in ROLL]))
        values = f["grid"]
        for i, job in enumerate(f["jobs"]):
            SHORT[tuple(job)] = values[i]
    require(len(SHORT) == SPEC["滚动配置"], "滚动对照数不足")


def sparsity(cfg, active, held):
    quiet = {}
    for alt, label, _, _, parts, _ in STARTS:
        if label != "全程":
            continue
        targets = np.concatenate([INPUTS[int(cfg[8]), 200, k][6][a:b] for k, a, b in parts])
        quiet[alt] = empty_days(targets, active[alt], held)
    return quiet


def fast(cfg, active, held, grace, rule, alt, a, b, parts, details, quiet):
    state, ledger, log = fresh(CAPITAL, (b - a) // 24, details)
    first = (CONFIGS[alt][a] + 28800) // 86400
    i = int(np.searchsorted(DATE[alt], CONFIGS[alt][a]))
    enabled = active[alt][i : i + len(ledger)]
    skip = quiet[alt][i : i + len(ledger)]
    for key, left, right in parts:
        args = INPUTS[int(cfg[8]), 200, key]
        code, h, m = sparse(
            *args, cfg, left, right, state, first, ledger, enabled, held, log, grace, rule, skip
        )
        if code:
            return code, int(args[0][h] + m * 60), ledger, state, log[log[:, 0] > 0] if details else None
    require(
        not ledger[~enabled, 5].any()
        and abs(ledger[:, 13].sum() - ledger[:, 19].sum()) < 1e-6
        and not ledger[-1, 20],
        "空仓时间或期末现金不符",
    )
    return 0, -1, ledger, state, indexes(log, ledger) if details else None


def measured(job):
    cfg, active = conditions(job)
    held = job[4]
    grace, rule = STUDY["补足"][job[-1]]
    alt, _, a, b, parts, _ = STARTS[0]
    common = (cfg, active, held, grace, rule, alt, a, b, parts, True)
    quiet = sparsity(cfg, active, held)
    results = []
    for i in range(SPEC["样本重复"] + 1):
        times = np.zeros(2)
        values = {}
        for strategy in (0, 1) if i % 2 == 0 else (1, 0):
            t = time.monotonic()
            output = fast(*common, quiet) if strategy else simulate(*common)
            times[strategy] = time.monotonic() - t
            values[strategy] = output
        for before, after in zip(values[0], values[1], strict=True):
            np.testing.assert_array_equal(before, after)
        if i:
            results.append([*job, i, int(quiet[alt].sum()), times[0], times[1], times[0] / times[1]])
    return results


def run(job):
    cfg, active = conditions(job)
    _, mm, _, _, held, _, mode = job
    grace, rule = STUDY["补足"][mode]
    quiet = sparsity(cfg, active, held)
    rows = []
    matched = trades = 0
    for alt, label, a, b, parts, months in STARTS:
        detail = label == "全程" and primary(job)
        status, fail, ledger, state, fills = fast(
            cfg, active, held, grace, rule, alt, a, b, parts, detail, quiet
        )
        values = score_days(CONFIGS[alt][a], ledger, state, CAPITAL, status, fail, GOAL, months)
        extra = reconcile(ledger[:, :23], CAPITAL, GOAL, not status)
        good = (ledger[:, 13] >= GOAL) & (ledger[:, 19] >= GOAL)
        count = int(sum(good[left:right].all() for left, right in months)) if not status else 0
        margins = ledger[np.isfinite(ledger[:, 11]), 11]
        totals = [
            *values,
            *extra,
            count,
            float(margins.min()) if len(margins) else None,
            *ledger[:, 23:].sum(0),
        ]
        rows.append([*job, alt, label, *totals])
        if label == "全程" and mm == 0.05:
            np.testing.assert_array_equal(ledger, LONG[(*job, alt)])
            matched += 1
        if detail:
            key = "-".join(map(str, (*job, alt)))
            np.testing.assert_array_equal(fills, TRADES[key])
            trades += len(fills)
    if primary(job):
        grid = np.empty((len(ROLL), len(COLS) + 4))
        for i, (_, alt, a, b, parts) in enumerate(ROLL):
            status, fail, ledger, state, _ = fast(
                cfg, active, held, grace, rule, alt, a, b, parts, False, quiet
            )
            values = summary(ledger, status, fail, state[4])
            mask = (ledger[:, 1] > 0) & (ledger[:, 13] >= GOAL) & (ledger[:, 19] >= GOAL)
            high, _ = streak(mask)
            grid[i] = [*values, mask.sum(), high, int(not status and high == 30), (ledger[:, 20] > 0).sum()]
        np.testing.assert_array_equal(grid, SHORT[job])
    return rows, matched, trades


def main(workers):
    begin = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()),
        "核对来源变更",
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/sparse_account.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / f) == v for f, v in old["files"].items()),
            "已验证结果改变",
        )
        return
    prepare()
    plan = jobs()
    require(len(plan) == SPEC["样本数"], "作业范围错误")
    samples = [p for p in plan if primary(p) and not p[2] and p[-1] in (0, 3)]
    timings = []
    for job in samples:
        timings.extend(measured(job))
    launch = time.monotonic()
    print("相同输入速度", np.median([r[-1] for r in timings]), "预热与对照", launch - begin, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results = list(pool.map(run, plan))
    finish = time.monotonic()
    rows = [r for report, _, _ in results for r in report]
    require(len(rows) == SPEC["长期"], "账户明细遗漏")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with (ORIGINAL / "accounts.csv").open(encoding="utf-8-sig") as stream:
        names = stream.readline().strip().split(",")
    write_csv(OUTPUT / "accounts.csv", names, rows)
    require(digest(OUTPUT / "accounts.csv") == digest(ORIGINAL / "accounts.csv"), "结果文件逐字节核对失败")
    write_csv(
        OUTPUT / "timings.csv",
        [
            "环境",
            "维护率",
            "剔除",
            "候选",
            "隔夜",
            "复投",
            "补单",
            "序号",
            "省略日",
            "参考秒",
            "新版秒",
            "加速比",
        ],
        timings,
    )
    files = {k: digest(OUTPUT / k) for k in ("accounts.csv", "timings.csv")}
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "cases": len(rows),
            "grids": len(SHORT) * len(ROLL),
            "ledgers": sum(v[1] for v in results),
            "fills": sum(v[2] for v in results),
            "speed": float(np.median([r[-1] for r in timings])),
            "compileCheck": launch - begin,
            "run": finish - launch,
        },
    )
    print("完整复核", len(rows), len(SHORT) * len(ROLL), finish - launch, time.monotonic() - begin)


if __name__ == "__main__":
    main(int(sys.argv[1]))
