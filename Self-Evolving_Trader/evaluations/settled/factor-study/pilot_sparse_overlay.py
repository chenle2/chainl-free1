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
from pilot_entry_confirmation import OUTPUT as PREVIOUS
from pilot_portfolio_verification import CUTS
from pilot_risk_stability import OUTPUT as CORE
from pilot_signal_refresh import MOVES
from pilot_signal_refresh import SPEC as GUARD
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.risk_paths import Route, expand_intents
from sim.signal_refresh import guard
from sim.sparse_overlay import supplemental, timeline_blocked

OUTPUT = HOME / "sparse-opportunity-overlay-254"
PLAN = OUTPUT.with_suffix(".json")
KEY = "c0bf849dec18b7b5befe976a051a38cf29e2e96a2d6a17b4a5d9222250ccfea1"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/sparse_overlay.py"))}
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


OPTIONS = {}
STARTS = {}
REFERENCE = {}
BASELINE = {}
FIELDS = ["原编号", "环境", "名单", "剔除", "方案", "组合", "起点"]


def prepare():
    assemble()
    for row in tab(CORE / "results.csv").itertuples():
        if row.编号 in SPEC["候选"]:
            REFERENCE[row.编号, row.环境, row.名单, row.剔除, row.起始月] = row
    ids = set()
    with (
        np.load(PREVIOUS / "screen.npz", allow_pickle=False) as table,
        np.load(PREVIOUS / "entries.npz", allow_pickle=False) as z,
    ):
        policies = table["policies"]
        np.testing.assert_array_equal(z["clock"][::24], STAMPS)
        for name in z.files:
            if name == "clock":
                continue
            idx, a, b = map(int, name.split("-"))
            ids.add(idx)
            hold = int(policies[idx, 1])
            times = z[name]
            orders, access = expand_intents(times, np.full(len(times), hold), CUTS[a], 20)
            for e in SPEC["环境"]:
                raw = Route(orders, access, np.ones((len(STAMPS), 8)), np.ones(len(STAMPS), bool))
                values, aggregate = MOVES[e, a, 0]
                gate, _, _ = guard(raw, values, aggregate, GUARD["门槛"][1], GUARD["样本"])
                OPTIONS[e, a, b, idx] = (gate.orders, gate.permitted)
    require(SPEC["主方案"] in ids, "缺少预定比较")
    return sorted(ids)


def trade_plan(job):
    origin, e, a, b, model, mode = job
    base, cfg = plan(origin, e, a, b)
    if not mode:
        return base, cfg
    route = supplemental(base, *OPTIONS[e, a, b, model], mode)
    require(
        cfg[1] == SPEC["杠杆"]
        and cfg[0] == SPEC["初始"]
        and np.all(route.calendar[:, 4] <= SPEC["名义"])
        and np.all(route.calendar[:, 7] <= SPEC["日损"]),
        "组合增加风险预算",
    )
    return route, cfg


def run(job):
    origin, e, a, b, _model, mode = job
    route, cfg = trade_plan(job)
    reports = []
    examples = {}
    actions = []
    for label, start in [("全程", 0), ("2026-01", FIRST["2026-01"])]:
        log = not (a or b)
        metrics, ledger, trades = calculate(route, SOURCE[a], cfg, start, len(STAMPS), log)
        key = origin, e, a, b, label
        if not mode:
            previous = REFERENCE[key]
            require(
                previous.状态 == metrics[0]
                and abs(previous.已结余额 - metrics[4]) < 1e-6
                and previous.连续 == metrics[20],
                "历史基准未核平",
            )
            BASELINE[key] = metrics, trades
        own, prior = BASELINE[key]
        base = BASELINE[0, e, a, b, label][0]
        reports.append([*job, label, *metrics, *compare(base, metrics), *compare(own, metrics)])
        if log:
            actions.append([*job, label, *timeline_blocked(prior, trades)])
            examples[label] = ledger
    return reports, actions, examples


def main(workers):
    t = time.monotonic()
    meta = verified()
    if meta is None:
        return
    ids = prepare()
    controls = [(i, e, a, b, -1, 0) for i in SPEC["候选"] for e in (0, 1) for a in (0, 1) for b in (0, 1)]
    results = [run(key) for key in controls]
    jobs = [
        (i, e, a, b, k, m)
        for i, e, a, b, _, _ in controls
        for k in ids
        for m in ([1, 2, 3, 4] if i == 0 else [4])
    ]
    ready = time.monotonic()
    print("复现原策略", len(jobs), ready - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results.extend(pool.map(run, jobs, chunksize=3))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    samples = {}
    for job, batch in zip(controls + jobs, results, strict=True):
        for label, x in batch[2].items():
            samples["_".join(map(str, (*job, label)))] = x
    rows = [v for r in results for v in r[0]]
    changes = [v for r in results for v in r[1]]
    header = FIELDS + HEAD + CHANGE + ["对应" + k for k in CHANGE]
    require(all(len(r) == len(header) for r in rows), "评估字段错位")
    write_csv(OUTPUT / "accounts.csv", header, rows)
    write_csv(
        OUTPUT / "actions.csv",
        FIELDS + ["原始成交", "新组成交", "共同成交", "减少", "增加", "数量变化"],
        changes,
    )
    np.savez_compressed(OUTPUT / "days.npz", **samples)
    files = {k: digest(OUTPUT / k) for k in ("accounts.csv", "actions.csv", "days.npz")}
    frozen(
        OUTPUT / "proof.json",
        {
            **meta,
            "files": files,
            "records": len(rows),
            "passed": sum(int(v[len(FIELDS) + 21] or 0) for v in rows),
            "prep": ready - t,
            "elapsed": time.monotonic() - t,
        },
    )
    print("完成", len(rows), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
