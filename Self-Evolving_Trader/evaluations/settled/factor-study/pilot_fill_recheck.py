from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_carry_scale import OUTPUT as PRIOR
from pilot_carry_scale import parameters, prepare
from pilot_cash_rolling import COLS, summary
from pilot_overnight import CONFIGS, DATE, INPUTS, ROLL, STARTS
from pilot_partial_account import fresh, indexes
from pressure_audit import HOME, tab

from sim.continuous_cash import score_days
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.overnight_cash import reconcile
from sim.partial_account import staged
from sim.rate_audit import write_csv
from sim.realized_days import streak
from sim.regime_observation import digest

OUTPUT = HOME / "fill-recheck-216"
PLAN = OUTPUT.with_suffix(".json")
KEY = "7dd053ea14bdf62cd71c0d36a8e33296e700b598d1371ae25a073311ea883291"
SPEC = read(PLAN)["design"]
GOAL = SPEC["日额"]
CAPITAL = SPEC["资金"]
HEAD = []
CONTROL = {}
EXPECTED = {}
ORIGINAL = {}


def initialize():
    prepare()
    frame = tab(PRIOR / "accounts.csv")
    HEAD.extend(frame.columns[10:])
    for r in frame.itertuples():
        if r.杠杆 == 2 and r.止盈触发 == 10.1 and r.复投 in SPEC["复投"]:
            CONTROL[r.环境, r.维护率, r.剔除, r.候选, r.隔夜规则, r.复投, r.名单, r.起始月] = r
    with np.load(PRIOR / "windows.npz", allow_pickle=False) as previous:
        np.testing.assert_array_equal(previous["starts"], np.array([r[:2] for r in ROLL]))
        matrix = previous["grid"]
        for i, (e, mm, ban, n, k, lev, f, v) in enumerate(previous["jobs"]):
            if lev == 2 and v == 10.1 and f in SPEC["复投"]:
                EXPECTED[e, mm, ban, n, k, f] = matrix[i]
    with np.load(PRIOR / "days.npz", allow_pickle=False) as previous:
        matrix = previous["ledger"]
        for i, (e, mm, ban, n, k, lev, f, v, alt) in enumerate(previous["jobs"]):
            if lev == 2 and v == 10.1 and f in SPEC["复投"]:
                ORIGINAL[e, mm, ban, n, k, f, alt] = matrix[i]


def conditions(job):
    e, mm, b, n, hold, fraction, _ = job
    return parameters((e, mm, b, n, hold, 2, fraction, 10.1))


def primary(job):
    _, mm, _, n, k, f, _ = job
    return mm == 0.05 and n == SPEC["主候选"] and k == SPEC["主隔夜"] and f == SPEC["主复投"]


def simulate(cfg, active, hold, grace, rule, alt, a, b, parts, details):
    state, ledger, log = fresh(CAPITAL, (b - a) // 24, details)
    origin = (CONFIGS[alt][a] + 28800) // 86400
    first = int(np.searchsorted(DATE[alt], CONFIGS[alt][a]))
    enabled = active[alt][first : first + len(ledger)]
    for key, left, right in parts:
        src = INPUTS[int(cfg[8]), 200, key]
        status, h, m = staged(*src, cfg, left, right, state, origin, ledger, enabled, hold, log, grace, rule)
        if status:
            return status, int(src[0][h] + 60 * m), ledger, state, log[log[:, 0] > 0] if details else None
    require(
        not ledger[~enabled, 5].any()
        and abs(ledger[:, 13].sum() - ledger[:, 19].sum()) < 1e-6
        and ledger[-1, 20] == 0,
        "准入或期末结清异常",
    )
    return 0, -1, ledger, state, indexes(log, ledger) if details else None


def run(job):
    cfg, active = conditions(job)
    _, mm, _, _, held, _, mode = job
    grace, rule = SPEC["补足"][mode]
    records = []
    examples = []
    activity = {}
    for alt, label, a, b, parts, months in STARTS:
        detail = label == "全程" and primary(job)
        status, fail, ledger, state, fills = simulate(
            cfg, active, held, grace, rule, alt, a, b, parts, detail
        )
        metrics = score_days(CONFIGS[alt][a], ledger, state, CAPITAL, status, fail, GOAL, months)
        extras = reconcile(ledger[:, :23], CAPITAL, GOAL, not status)
        good = (ledger[:, 13] >= GOAL) & (ledger[:, 19] >= GOAL)
        count = int(sum(good[left:right].all() for left, right in months)) if not status else 0
        margins = ledger[np.isfinite(ledger[:, 11]), 11]
        totals = [
            *metrics,
            *extras,
            count,
            float(margins.min()) if len(margins) else None,
            *ledger[:, 23:].sum(0),
        ]
        if not mode:
            ref = CONTROL[(*job[:6], alt, label)]
            require(
                ref.状态 == status
                and ref.结清天数 == metrics[2]
                and ref.最长双达标 == extras[1]
                and abs(ref.已结净额 - metrics[5]) < 1e-6,
                "基准长期核验失败",
            )
            key = (*job[:6], alt)
            if label == "全程" and key in ORIGINAL:
                np.testing.assert_allclose(ledger[:, :23], ORIGINAL[key], atol=1e-6, rtol=0)
        records.append([*job, alt, label, *totals])
        if label == "全程" and mm == 0.05:
            examples.append(([*job, alt], ledger))
        if detail:
            activity["-".join(map(str, (*job, alt)))] = fills
        if extras[2] or count:
            folder = OUTPUT / "qualified"
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / ("-".join(map(str, (*job, alt, label))) + ".npz"), ledger=ledger)
    windows = None
    if primary(job):
        windows = np.empty((len(ROLL), len(COLS) + 4))
        for i, (_, alt, a, b, parts) in enumerate(ROLL):
            flag, failed, ledger, state, _ = simulate(cfg, active, held, grace, rule, alt, a, b, parts, False)
            actual = summary(ledger, flag, failed, state[4])
            yes = (ledger[:, 1] > 0) & (ledger[:, 13] >= GOAL) & (ledger[:, 19] >= GOAL)
            run_length, _ = streak(yes)
            windows[i] = [
                *actual,
                yes.sum(),
                run_length,
                int(not flag and run_length == 30),
                (ledger[:, 20] > 0).sum(),
            ]
        if not mode and job[:6] in EXPECTED:
            np.testing.assert_allclose(windows, EXPECTED[job[:6]], atol=1e-6, rtol=0, equal_nan=True)
    return records, examples, activity, windows


def jobs():
    return [
        (e, m, b, i, k, f, mode)
        for e in SPEC["环境"]
        for m in SPEC["维护率"]
        for b in (0, 1)
        for i in SPEC["候选"]
        for k in SPEC["隔夜"]
        for f in SPEC["复投"]
        for mode in range(len(SPEC["补足"]))
        if (i == SPEC["主候选"] and k == SPEC["主隔夜"] and (m == 0.05 or f == SPEC["主复投"]))
        or (mode in (0, SPEC["主项"]) and m == 0.05)
    ]


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "预登记依据不符",
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__))}
    if proof.exists():
        previous = read(proof)
        require(
            all(previous[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in previous["files"].items()),
            "证据变化",
        )
        return
    initialize()
    settings = jobs()
    first = next(v for v in settings if primary(v) and not v[-1] and not v[2])
    run(first)
    ready = time.monotonic()
    print("第一组完整起点核验", len(settings), ready - start, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        runs = list(pool.map(run, settings))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    rows = [row for result in runs for row in result[0]]
    columns = (
        ["环境", "维护率", "剔除", "候选", "隔夜规则", "复投", "补单", "名单", "起始月"]
        + HEAD
        + ["后续笔数", "后续金额", "新增首单", "预算收紧", "重试"]
    )
    require(
        len(rows) == len(settings) * len(STARTS) and all(len(r) == len(columns) for r in rows),
        "连续结果数量或字段错误",
    )
    write_csv(OUTPUT / "accounts.csv", columns, rows)
    primary_paths = [r for v in runs for r in v[1]]
    recorded = {k: x for v in runs for k, x in v[2].items()}
    samples = [
        (item, result[3]) for item, result in zip(settings, runs, strict=True) if result[3] is not None
    ]
    grid = np.stack([v[1] for v in samples])
    require(grid.shape == (len(samples), len(ROLL), len(COLS) + 4), "30日起点个数不符")
    np.savez_compressed(
        OUTPUT / "windows.npz",
        grid=grid,
        jobs=np.asarray([v[0] for v in samples]),
        starts=np.array([r[:2] for r in ROLL]),
    )
    np.savez_compressed(
        OUTPUT / "examples.npz",
        ledger=np.stack([r[1] for r in primary_paths]),
        jobs=np.asarray([r[0] for r in primary_paths]),
    )
    np.savez_compressed(OUTPUT / "fills.npz", **recorded)
    files = {
        name: digest(OUTPUT / name) for name in ("windows.npz", "examples.npz", "accounts.csv", "fills.npz")
    }
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "qualified").glob("*.npz")})
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "accounts": len(rows),
            "passed": int(grid[:, :, -2].sum()),
            "prep": ready - start,
            "time": time.monotonic() - start,
        },
    )
    print("长期路径", len(rows), grid.shape, int(grid[:, :, -2].sum()), time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
