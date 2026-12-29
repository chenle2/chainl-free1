from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_cash_rolling import COLS, summary
from pilot_overnight import (
    CANDIDATES,
    CODES,
    CONFIGS,
    ROLL,
    STARTS,
    initialize,
    routes,
    run_account,
)
from pilot_overnight import OUTPUT as REFERENCE
from pressure_audit import HOME, tab

from sim.continuous_cash import score_days
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.overnight_cash import reconcile
from sim.rate_audit import write_csv
from sim.realized_days import streak
from sim.regime_observation import digest

OUTPUT = HOME / "carry-scale-207"
PLAN = OUTPUT.with_suffix(".json")
KEY = "83b780a2edf3400e50dc2094d00db42b3644311b546bb7655fcf879072995a4e"
SPEC = read(PLAN)["design"]
OLD = {}
WINDOWS = {}
HEADER = []
TARGET = SPEC["日目标"]


def prepare():
    initialize()
    table = tab(REFERENCE / "accounts.csv")
    HEADER.extend(table.columns[7:])
    for v in table.itertuples():
        OLD[v.环境, v.维护率, v.剔除, v.候选, v.隔夜规则, v.名单, v.起始月] = v
    with np.load(REFERENCE / "windows.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(np.array([row[:2] for row in ROLL]), data["starts"])
        archive = data["grid"]
        for i, job in enumerate(data["jobs"]):
            WINDOWS[tuple(job)] = archive[i]


def parameters(job):
    e, mm, ban, n, _, lev, f, limit = job
    index = CANDIDATES[n]
    cfg = routes(e, mm, ban, 1, index, CODES)
    cfg[1] = lev
    cfg[3] = f
    cfg[5] = limit
    require(cfg[2] == 1.2 and cfg[0] == 80.0 and cfg[1] >= 2, "同量风险对照偏离")
    return cfg, {a: CODES[a, ban][index] >= 0 for a in (0, 1)}


def run(job):
    cfg, active = parameters(job)
    _, mm, ban, _, policy, lev, f, threshold = job
    fixed = lev == 2 and f == 0.5 and threshold == 10.1
    statements = []
    examples = []
    for alt, label, a, b, scope, months in STARTS:
        t = int(CONFIGS[alt][a])
        flag, fail, days, state, _ = run_account(cfg, active, policy, alt, a, b, scope, False)
        values = score_days(t, days, state, 80.0, flag, fail, TARGET, months)
        extra = reconcile(days, 80.0, TARGET, flag == 0)
        hit = (days[:, 13] >= TARGET) & (days[:, 19] >= TARGET)
        passed = int(sum(hit[first:last].all() for first, last in months)) if not flag else 0
        margins = days[np.isfinite(days[:, 11]), 11]
        reserve = float(margins.min()) if len(margins) else None
        if fixed:
            old = OLD[(*job[:5], alt, label)]
            require(
                old.状态 == flag
                and old.结清天数 == values[2]
                and abs(old.已结净额 - values[5]) < 1e-6
                and old.最长双达标 == extra[1],
                "控制账户差异",
            )
        statements.append([*job, alt, label, *values, *extra, passed, reserve])
        if label == "全程" and mm == 0.05 and not ban and threshold == 10.1:
            examples.append(([*job, alt], days))
        if extra[2] or passed:
            folder = OUTPUT / "qualified"
            folder.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(folder / ("-".join(map(str, (*job, alt, label))) + ".npz"), ledger=days)
    windows = None
    if fixed or (threshold == 10.1 and mm == 0.05 and not ban):
        windows = np.empty((len(ROLL), len(COLS) + 4))
        for i, (_, alt, a, b, scope) in enumerate(ROLL):
            flag, fail, days, state, _ = run_account(cfg, active, policy, alt, a, b, scope, False)
            reference = summary(days, flag, fail, state[4])
            confirmed = (days[:, 1] > 0) & (days[:, 13] >= TARGET) & (days[:, 19] >= TARGET)
            longest, _ = streak(confirmed)
            windows[i] = [
                *reference,
                confirmed.sum(),
                longest,
                int(not flag and longest == 30),
                (days[:, 20] > 0).sum(),
            ]
            if not flag:
                require(abs(days[:, 13].sum() - days[:, 19].sum()) < 1e-6 and not days[-1, 20], "权益偏差")
        if fixed:
            np.testing.assert_array_equal(windows, WINDOWS[job[:5]])
    return statements, examples, windows


def settings():
    records = []
    for e in SPEC["环境"]:
        for mm in SPEC["维护率"]:
            for b in (0, 1):
                for n in SPEC["候选"]:
                    for k in SPEC["隔夜"]:
                        for lev in SPEC["杠杆"]:
                            for f in SPEC["复投"]:
                                for t in SPEC["退出"]:
                                    if lev != 2 and (b or t != 10.1 or f not in (0.25, 0.5)):
                                        continue
                                    if mm != 0.05 and (t != 10.1 or f not in (0.25, 0.5)):
                                        continue
                                    records.append((e, mm, b, n, k, lev, f, t))
    return records


def main(workers):
    begin = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "归档输入变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        saved = read(proof)
        require(
            all(saved[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == h for k, h in saved["files"].items()),
            "回放证据变化",
        )
        return
    prepare()
    jobs = settings()
    run(next(r for r in jobs if r[4:] == (2, 2, 0.5, 10.1)))
    start = time.monotonic()
    print("已核对控制", len(jobs), start - begin, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        output = list(pool.map(run, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = [r for v in output for r in v[0]]
    labels = (
        ["环境", "维护率", "剔除", "候选", "隔夜规则", "杠杆", "复投", "止盈触发", "名单", "起始月"]
        + HEADER
        + ["最少逐仓余量"]
    )
    require(len(rows) == len(jobs) * len(STARTS) and all(len(r) == len(labels) for r in rows), "汇总数量不符")
    write_csv(OUTPUT / "accounts.csv", labels, rows)
    samples = [r for v in output for r in v[1]]
    windows = [(job, r[2]) for job, r in zip(jobs, output, strict=True) if r[2] is not None]
    grid = np.stack([d for _, d in windows])
    require(grid.shape[1:] == (len(ROLL), len(COLS) + 4), "滚动时间范围有误")
    np.savez_compressed(
        OUTPUT / "windows.npz",
        jobs=np.asarray([j for j, _ in windows]),
        grid=grid,
        starts=np.array([r[:2] for r in ROLL]),
    )
    np.savez_compressed(
        OUTPUT / "days.npz", jobs=np.array([j for j, _ in samples]), ledger=np.stack([d for _, d in samples])
    )
    files = {f: digest(OUTPUT / f) for f in ["accounts.csv", "windows.npz", "days.npz"]}
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "qualified").glob("*.npz")})
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "accounts": len(rows),
            "passed": int(grid[:, :, -2].sum()),
            "elapsed": time.monotonic() - begin,
        },
    )
    print(len(rows), grid.shape, int(grid[:, :, -2].sum()), time.monotonic() - begin)


if __name__ == "__main__":
    main(int(sys.argv[1]))
