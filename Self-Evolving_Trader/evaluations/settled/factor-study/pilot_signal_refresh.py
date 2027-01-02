from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_adaptive_election import OUTPUT as OLD
from pilot_portfolio_verification import (
    BASE,
    CUTS,
    FIRST,
    SOURCE,
    STAMPS,
    calculate,
    params,
    setup,
)
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.risk_paths import HEAD, candidate_windows, expand_intents, extend_route
from sim.signal_refresh import change_at, guard, movement

OUTPUT = HOME / "signal-refresh-242"
PLAN = OUTPUT.with_suffix(".json")
KEY = "98c3ea74805721d15b9823de41129bfa84f2b57ef8cb4b5392fa66c45c9a1cc4"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/signal_refresh.py"))}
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


ROUTES = {}
MOVES = {}
PREVIOUS = {}
REFERENCES = {}
FIELDS = ["环境", "名单", "剔除", "方案", "规则"]


def load_routes():
    setup()
    with np.load(OLD / "intents.npz", allow_pickle=False) as z:
        for a in (0, 1):
            for b in (0, 1):
                for k in SPEC["方案"]:
                    extra = None
                    if k >= 0:
                        values = z[f"{k}-{a}-{b}"]
                        extra = expand_intents(values[0], values[1], CUTS[a], 20)
                    for e in SPEC["环境"]:
                        baseline = BASE[e, a, b]
                        ROUTES[e, a, b, k] = baseline if extra is None else extend_route(baseline, *extra, 2)
    for a in (0, 1):
        for e in SPEC["环境"]:
            for lag in {p[-1] for p in SPEC["门槛"]}:
                values = np.concatenate(
                    [change_at(v[5], SPEC["信号"], SPEC["成交"][e], lag) for v in SOURCE[a]]
                )
                MOVES[e, a, lag] = values, movement(values, SPEC["样本"])
    with (
        np.load(OLD / "days.npz", allow_pickle=False) as d,
        np.load(OLD / "fills.npz", allow_pickle=False) as f,
    ):
        for key in ROUTES:
            e, a, b, k = key
            name = f"{e}_{a}_{b}_2_{k}_{0 if k < 0 else 2}_全程"
            PREVIOUS[key] = (d[name], f[name])
    for row in tab(OLD / "accounts.csv").itertuples():
        REFERENCES[row.环境, row.名单, row.剔除, row.方案, row.起始月] = row


def replay_paths(job, route):
    e, a, b, k, r = job
    cfg = params(e, SPEC["杠杆"])
    require(cfg[0] == SPEC["本金"] and cfg[2] == SPEC["名义"] and cfg[3] == SPEC["复投"], "账户设置变化")
    rows = []
    windows = []
    examples = {}
    n = len(STAMPS)
    for label, i in [("全程", 0), *FIRST.items()]:
        if label != "全程" and label < "2026-01" and a:
            continue
        log = label in ("全程", "2026-01")
        out, days, orders = calculate(route, SOURCE[a], cfg, i, n, log)
        if r == 0:
            ref = REFERENCES[e, a, b, k, label]
            require(
                out[0] == ref.状态 and out[3] == ref.结清 and abs(out[4] - ref.已结余额) < 1e-6,
                "原始模拟未复现",
            )
            if label == "全程":
                old, ledger = PREVIOUS[e, a, b, k]
                np.testing.assert_allclose(days, old, atol=1e-6, rtol=0)
                np.testing.assert_allclose(orders, ledger, atol=1e-6, rtol=0)
        rows.append([*job, label, STAMPS[i], *out])
        if log:
            examples[label] = (days, orders)
    for left in candidate_windows(route, 30):
        if a and STAMPS[left] < STAMPS[FIRST["2026-01"]]:
            continue
        out, days, _ = calculate(route, SOURCE[a], cfg, left, left + 30, False)
        windows.append([*job, STAMPS[left], *out])
        if out[21]:
            _, days, orders = calculate(route, SOURCE[a], cfg, left, left + 30, True)
            examples[str(STAMPS[left])] = (days, orders)
    return rows, windows, examples


def run(job):
    e, a, b, k, r = job
    settings = SPEC["门槛"][r]
    value, aggregate = MOVES[e, a, settings[-1]]
    original = ROUTES[e, a, b, k]
    route, mask, details = guard(original, value, aggregate, settings, SPEC["样本"])
    rows, windows, samples = replay_paths(job, route)
    actual = PREVIOUS[e, a, b, k][1]
    old = actual[actual[:, 6] == 0]
    new = samples["全程"][1]
    new = new[new[:, 6] == 0]

    def hours(fills):
        return set(((fills[:, 0].astype(np.int64) - STAMPS[0]) // 3600).tolist())

    opening = hours(old)
    now = hours(new)
    require(not mask[list(now)].any(), "拒绝开仓后仍有成交")
    triggered = [
        [*job, int(t) * 3600 + STAMPS[0], int(t in opening), *record[1:]]
        for record in details
        for t in [int(record[0])]
    ]
    count = [
        *job,
        int(mask.sum()),
        len(opening),
        len(now),
        int(mask[list(opening)].sum()),
        len(opening - now),
        len(now - opening),
    ]
    return rows, windows, samples, triggered, count


def archive(folder, meta, jobs, workers, t, ready):
    run(jobs[0])
    started = time.monotonic()
    print("控制逐笔复现", len(jobs), started - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        output = list(pool.map(run, jobs))
    folder.mkdir(exist_ok=True, parents=True)
    samples = {}
    trades = {}
    records = [row for batch in output for row in batch[0]]
    windows = [row for batch in output for row in batch[1]]
    events = [row for batch in output for row in batch[3]]
    for job, batch in zip(jobs, output, strict=True):
        for label, (daily, trace) in batch[2].items():
            name = "_".join(map(str, (*job, label)))
            samples[name] = daily
            trades[name] = trace
    tables = [
        ("accounts.csv", FIELDS + ["起始月", "时刻"] + HEAD, records),
        ("windows.csv", FIELDS + ["起点"] + HEAD, windows),
        (
            "events.csv",
            FIELDS
            + [
                "整点",
                "原有开仓",
                "标的序号",
                "方向",
                "个币变化",
                "市场变化",
                "同向占比",
                "有效数",
                "个币",
                "整体",
                "缺失",
            ],
            events,
        ),
        (
            "activity.csv",
            FIELDS + ["触发小时", "原开仓时点", "新开仓时点", "重合时点", "减少时点", "新增时点"],
            [batch[4] for batch in output],
        ),
    ]
    for name, header, rows in tables:
        require(all(len(v) == len(header) for v in rows), "输出字段不匹配")
        write_csv(folder / name, header, rows)
    np.savez_compressed(folder / "days.npz", **samples)
    np.savez_compressed(folder / "fills.npz", **trades)
    files = {
        name: digest(folder / name)
        for name in ["accounts.csv", "windows.csv", "activity.csv", "events.csv", "days.npz", "fills.npz"]
    }
    frozen(
        folder / "proof.json",
        {
            **meta,
            "files": files,
            "paths": len(records),
            "windows": len(windows),
            "passed": sum(r[len(FIELDS) + 1 + 21] for r in windows),
            "long": sum(r[len(FIELDS) + 2 + 21] for r in records),
            "prep": ready - t,
            "elapsed": time.monotonic() - t,
        },
    )
    print("完成", len(records), len(windows), len(events), time.monotonic() - t)


def main(workers):
    t = time.monotonic()
    meta = verified()
    if meta is None:
        return
    load_routes()
    jobs = [
        (*key, r) for key in ROUTES for r in range(len(SPEC["门槛"])) if r in (0, 1) or key[1:3] == (0, 0)
    ]
    archive(OUTPUT, meta, jobs, workers, t, time.monotonic())


if __name__ == "__main__":
    main(int(sys.argv[1]))
