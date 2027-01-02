from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_bounded_exits import (
    CHANGE,
    FIRST,
    HEAD,
    SOURCE,
    STAMPS,
    assemble,
    calculate,
    compare,
    plan,
)
from pilot_conditional_opportunity import OUTPUT as FORECAST
from pilot_risk_stability import OUTPUT as BASE
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.matched_filter import affected, filtered, pauses
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "matched-entry-filter-252"
PLAN = OUTPUT.with_suffix(".json")
KEY = "997dd53f120ceae5d956e5ec8d406f6b9fe0d2921876f00705493f6c6a06bcda"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/matched_filter.py"))}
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


INPUTS = {}
OLD = {}
HEADERS = ["编号", "环境", "名单", "剔除", "规则", "起点"]


def prepare():
    assemble()
    with np.load(FORECAST / "periods.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["clock"][::24], STAMPS)
    for v in tab(BASE / "results.csv").itertuples():
        if v.编号 in SPEC["编号"]:
            OLD[v.编号, v.环境, v.名单, v.剔除, v.起始月] = v
    for a in (0, 1):
        path = FORECAST / f"scores-{a}.npy"
        require(digest(path) == read(FORECAST / "proof.json")["arrays"][path.name], "机会评分变化")
        scores = np.load(path, allow_pickle=False, mmap_mode="r")
        for e in SPEC["环境"]:
            for b in (0, 1):
                for i in SPEC["编号"]:
                    route, cfg = plan(i, e, a, b)
                    flags = pauses(route, scores, SPEC)
                    INPUTS[i, e, a, b] = (route, cfg, flags)


def run(job):
    i, e, a, b, m = job
    control, cfg, flags = INPUTS[i, e, a, b]
    route = filtered(control, flags[m])
    out = {}
    for label, at in [("全程", 0), ("2026-01", FIRST["2026-01"])]:
        record = not (a or b)
        summary, days, logs = calculate(route, SOURCE[a], cfg, at, len(STAMPS), record)
        if not m:
            prior = OLD[i, e, a, b, label]
            require(
                prior.状态 == summary[0]
                and prior.结清 == summary[3]
                and abs(prior.已结余额 - summary[4]) < 1e-6,
                "参照账户未复现",
            )
        out[label] = (summary, days if record else None, logs if record else None)
    return out


def main(workers):
    t = time.monotonic()
    meta = verified()
    if meta is None:
        return
    prepare()
    jobs = [(*k, m) for k in INPUTS for m in range(len(SPEC["条件"]))]
    run((0, 0, 0, 0, 0))
    ready = time.monotonic()
    print("账户准备", len(jobs), ready - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        tested = dict(zip(jobs, pool.map(run, jobs, chunksize=3), strict=True))
    rows = []
    samples = {}
    changes = []
    for job, entry in tested.items():
        i, e, a, b, m = job
        for label, (result, ledger, fills) in entry.items():
            ref, _, prior = tested[i, e, a, b, 0][label]
            base = tested[0, e, a, b, 0][label][0]
            versus = compare(base, result)
            own = compare(ref, result) if not ref[0] else [None] * len(CHANGE)
            rows.append([*job, label, *result, *versus, *own])
            if ledger is None:
                continue
            samples[f"{i}-{e}-{m}-{label}"] = ledger
            mask = INPUTS[i, e, a, b][2][m]
            start = 0 if label == "全程" else FIRST["2026-01"]
            changes.append([i, e, m, label, *affected(prior, fills, mask[24 * start :], STAMPS[start])])
    OUTPUT.mkdir(exist_ok=True, parents=True)
    columns = HEADERS + HEAD + CHANGE + ["同策略" + k for k in CHANGE]
    require(all(len(row) == len(columns) for row in rows), "核对字段数量")
    write_csv(OUTPUT / "accounts.csv", columns, rows)
    write_csv(
        OUTPUT / "actions.csv",
        [
            "编号",
            "环境",
            "规则",
            "起点",
            "预警小时",
            "原入场",
            "新入场",
            "预警重合",
            "减少开仓小时",
            "新增开仓小时",
        ],
        changes,
    )
    np.savez_compressed(OUTPUT / "days.npz", **samples)
    files = {name: digest(OUTPUT / name) for name in ("accounts.csv", "actions.csv", "days.npz")}
    frozen(
        OUTPUT / "proof.json",
        {
            **meta,
            "files": files,
            "n": len(rows),
            "prep": ready - t,
            "elapsed": time.monotonic() - t,
            "passed": sum(int(v[27] or 0) for v in rows),
        },
    )
    print("逐笔复验", len(rows), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
