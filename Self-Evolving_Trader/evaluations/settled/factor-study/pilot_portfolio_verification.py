from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_leveraged_calendar import INPUTS, parameters
from pilot_minute_archive import OUTPUT as CACHE
from pilot_minute_archive import load_verified
from pilot_opportunity_screen import OUTPUT as SCREEN
from pressure_audit import CASES, HOME, tab

from sim.context_library import interval
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.risk_paths import (
    HEAD,
    Route,
    calendar,
    candidate_windows,
    expand_intents,
    extend_route,
    replay,
    summary,
)

OUTPUT = HOME / "portfolio-verification-240"
PLAN = OUTPUT.with_suffix(".json")
KEY = "b4f111292ee124b5b15d3a8b15fec87ec7c92082826a18158b96b49f328cdb12"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/risk_paths.py"))}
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


LIBRARY = HOME / "rotation-library-199"
POLICIES = HOME / "family-capital-201"
ORIGINAL = HOME / "opposing-pressure-222"
BASE = {}
SOURCE = {}
FIRST = {}
CHECK = {}
LOGS = {}
CUTS = {}
PROPOSALS = {}
STAMPS = []
FIELDS = ["环境", "名单", "剔除", "杠杆", "方案", "组合"]


def params(e, lev):
    cfg = parameters(e, 2, 3, SPEC["维护率"], SPEC["触发"])
    cfg[1] = lev
    cfg[2] = SPEC["名义"]
    cfg[3] = SPEC["复投"]
    cfg[5] = SPEC["止盈"]
    require(cfg[0] == SPEC["初始"] and cfg[8] == SPEC["时点"][e] and cfg[7] == SPEC["日损"], "费用配置不符")
    return cfg


def blocks(data, keys):
    timestamps = np.concatenate([data[k]["clock"] for k in keys])
    limits = interval(timestamps, SPEC["偏移"])
    inputs = []
    bound = []
    offsets = []
    total = 0
    for k in keys:
        part = data[k]
        t = part["clock"]
        a = max(0, limits.start - total)
        b = min(len(t), limits.stop - total)
        total += len(t)
        spans = np.clip(part["ranges"] - a, 0, b - a)
        index = spans[:, 0] < spans[:, 1]
        spans = spans[index]
        inputs.append(
            (t[a:b], spans, part["lots"][index], part["market"][a:b], part["tape"][a:b], part["mark"][a:b])
        )
        offsets.append((k, a, b))
        bound.extend((spans[:, 1] + (bound[-1] if bound else 0)).tolist())
    return inputs, timestamps[limits], np.asarray(bound), offsets


def setup():
    raw = load_verified(read(PLAN)["inputs"][str(CACHE / "proof.json")], 6)
    matrix = tab(POLICIES / "policies.csv")
    (policy,) = matrix[(matrix.基础 == 36) & (matrix.编号 == 52) & (matrix.规则 == 2)].方案
    with (
        np.load(LIBRARY / "targets.npz", allow_pickle=False) as table,
        np.load(POLICIES / "policies.npz", allow_pickle=False) as masks,
    ):
        (ix,) = np.flatnonzero((table["jobs"] == [36, 52]).all(1))
        decisions = table["choices"][ix]
        for alt in (0, 1):
            keys = (*CASES[:3], (2026, alt))
            inputs, clock, ends, offsets = blocks(raw, keys)
            SOURCE[alt] = inputs
            CUTS[alt] = ends
            if not alt:
                STAMPS.extend(clock[::24].tolist())
            np.testing.assert_array_equal(STAMPS, clock[::24])
            np.testing.assert_array_equal(clock[::24], masks["stamp"])
            np.testing.assert_array_equal(table["series"][-len(STAMPS) :], masks["stamp"])
            for e in (0, 1):
                cfg = params(e, 2)
                allowed = np.concatenate([INPUTS[int(cfg[8]), 0, k][7][a:b] for k, a, b in offsets])
                for ban in (0, 1):
                    codes = masks[f"{alt}-{ban}"][policy]
                    require(set(codes.tolist()) <= {-1, ix}, "原始分组变化")
                    active = codes >= 0
                    selection = decisions[e, ban, alt, -len(codes) :].reshape(-1, 2).astype(np.int64)
                    selection[~active.repeat(24)] = 0
                    BASE[e, alt, ban] = Route(selection, allowed, calendar(len(active), cfg), active)
    with (
        np.load(ORIGINAL / "samples.npz", allow_pickle=False) as s,
        np.load(ORIGINAL / "trades.npz", allow_pickle=False) as t,
    ):
        values = s["ledger"]
        for i, (e, b, m, a) in enumerate(s["jobs"]):
            if not m:
                CHECK[e, a, b] = values[i]
                LOGS[e, a, b] = t[f"{e}-{b}-0-{a}"]
    days = np.array(STAMPS)
    months = ((days + SPEC["偏移"]) // 86400).astype("datetime64[D]").astype("datetime64[M]")
    for j in range(len(days)):
        if days[j] >= SPEC["研究起点"] and months[j] != months[j - 1]:
            FIRST[str(months[j])] = j
    require(len(FIRST) == 35 and STAMPS[FIRST["2026-01"]] == SPEC["后段"], "月初起点不完整")


def prepare():
    setup()
    with (
        np.load(SCREEN / "entries.npz", allow_pickle=False) as records,
        np.load(SCREEN / "screen.npz", allow_pickle=False) as prior,
    ):
        ids = []
        np.testing.assert_array_equal(records["clock"][::24], STAMPS)
        for tag in records.files:
            if tag == "clock":
                continue
            k, a, b = map(int, tag.split("-"))
            intent = records[tag]
            hold = int(prior["policies"][k, 1])
            PROPOSALS[k, a, b] = expand_intents(
                intent, np.full(len(intent), hold, dtype=np.int64), CUTS[a], 20
            )
            ids.append(k)
    require(SPEC["主项"] in ids, "预定对照缺失")
    return sorted(set(ids))


def calculate(route, source, cfg, a, b, logged):
    result = replay(route, source, cfg, a, b, logged)
    record = summary(*result[:4], route.calendar[a:b], cfg, SPEC["目标"])
    return record, result[2], result[4]


def evaluate(job):
    e, a, b, lev, k, kind = job
    base = BASE[e, a, b]
    route = base if not kind else extend_route(base, *PROPOSALS[k, a, b], kind)
    cfg = params(e, lev)
    markets = SOURCE[a]
    records = []
    samples = {}
    n = len(STAMPS)
    for name, i in [("全程", 0), *FIRST.items()]:
        if name != "全程" and name < "2026-01" and a:
            continue
        logged = name in ("全程", "2026-01")
        stats, ledger, trace = calculate(route, markets, cfg, i, n, logged)
        records.append([*job, name, STAMPS[i], *stats])
        if logged:
            if name == "全程" and k == -1 and lev == 2:
                np.testing.assert_allclose(ledger, CHECK[e, a, b], atol=1e-6, rtol=0)
                np.testing.assert_allclose(trace, LOGS[e, a, b], atol=1e-6, rtol=0)
            samples[name] = (ledger, trace)
    windows = candidate_windows(route, 30)
    results = []
    for left in windows:
        if a and STAMPS[left] < SPEC["后段"]:
            continue
        stats, ledger, fills = calculate(route, markets, cfg, left, left + 30, False)
        results.append([*job, STAMPS[left], *stats])
        if stats[21]:
            _, ledger, fills = calculate(route, markets, cfg, left, left + 30, True)
            samples[str(STAMPS[left])] = (ledger, fills)
    return records, results, samples


def simulate_grid(jobs, workers, folder):
    t = time.monotonic()
    evaluate(jobs[0])
    print("基准逐笔一致", len(jobs), time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        output = list(pool.map(evaluate, jobs))
    folder.mkdir(exist_ok=True, parents=True)
    accounts = [v for r in output for v in r[0]]
    qualified = [v for r in output for v in r[1]]
    samples = {}
    executions = {}
    for key, r in zip(jobs, output, strict=True):
        for label, (days, trades) in r[2].items():
            name = "_".join(map(str, (*key, label)))
            samples[name] = days
            executions[name] = trades
    head = FIELDS + ["起始月", "时刻"] + HEAD
    require(
        all(len(r) == len(head) for r in accounts) and all(len(r) == len(head) - 1 for r in qualified),
        "账户输出维度错误",
    )
    write_csv(folder / "accounts.csv", head, accounts)
    write_csv(folder / "windows.csv", FIELDS + ["起点"] + HEAD, qualified)
    np.savez_compressed(folder / "days.npz", **samples)
    np.savez_compressed(folder / "fills.npz", **executions)
    files = {k: digest(folder / k) for k in ("accounts.csv", "windows.csv", "days.npz", "fills.npz")}
    return {
        "files": files,
        "tested": len(accounts),
        "windows": len(qualified),
        "passed": sum(r[len(FIELDS) + 1 + 21] for r in qualified),
        "longConfirm": sum(r[len(FIELDS) + 2 + 21] for r in accounts),
    }


def main(workers):
    t = time.monotonic()
    meta = verified()
    if meta is None:
        return
    ids = prepare()
    ready = time.monotonic()
    jobs = [
        (e, a, b, l, k, kind)
        for e in SPEC["环境"]
        for a in (0, 1)
        for b in (0, 1)
        for l in SPEC["杠杆"]
        for k, kind in [(-1, 0), *((v, u) for v in ids for u in (1, 2))]
        if l == 2 or not (a or b)
    ]
    out = simulate_grid(jobs, workers, OUTPUT)
    frozen(OUTPUT / "proof.json", {**meta, **out, "prep": ready - t, "elapsed": time.monotonic() - t})
    print("完成", out["tested"], out["windows"], out["passed"], out["longConfirm"], time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
