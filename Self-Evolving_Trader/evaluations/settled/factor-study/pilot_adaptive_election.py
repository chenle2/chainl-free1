from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import RawArray, get_context
from pathlib import Path

import numpy as np
from pilot_opportunity_screen import DATA, PARAMS, init, proposals
from pilot_opportunity_screen import OUTPUT as SCREEN
from pilot_opportunity_screen import SPEC as POOL
from pilot_portfolio_verification import (
    BASE,
    CUTS,
    PROPOSALS,
    STAMPS,
    setup,
    simulate_grid,
)
from pressure_audit import HOME

from sim.adaptive_election import best_for_group, consensus, daily_proxy, schedule
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.opportunity_screen import openings
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.risk_paths import expand_intents

OUTPUT = HOME / "adaptive-election-241"
PLAN = OUTPUT.with_suffix(".json")
KEY = "a4380d48e4d2a8693aa1cc6b09365929b9b99a3dd83f1785423f79762dc022f9"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/adaptive_election.py"))}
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


A = {}
KEYS = {}
SCENARIOS = ((0, 0), (0, 1), (1, 0), (1, 1))


def shared(name, shape, dtype):
    data = np.dtype(dtype)
    allocation = RawArray("B", int(np.prod(shape)) * data.itemsize)
    A[name] = np.frombuffer(allocation, dtype=data).reshape(shape)


def signals(job):
    scenario, idx = job
    a, b = SCENARIOS[scenario]
    m, h, side, g = map(int, A["policies"][idx, :4])
    best, tickets, limits = proposals(a, b, m, h, side, g)
    days = PARAMS["start"]
    horizon = POOL["期限"].index(h)
    for n in range(idx, idx + KEYS["stride"]):
        policy = A["policies"][n]
        q = POOL["分位"].index(policy[4])
        moves = openings(best, tickets, limits[:, q], h, int(policy[5]))
        moves[: days * 24] = 0
        out, active = daily_proxy(moves, horizon, DATA[a][5], DATA[a][6], SPEC["阈值"], SPEC["日损"])
        A["pnl"][scenario, n] = out
        A["active"][scenario, n] = active
        A["intent"][scenario, n] = moves
    return True


def election(job):
    scenario, params, model = job
    a, b = SCENARIOS[scenario]
    span, paused, trim = params
    first = PARAMS["start"]
    stop = len(STAMPS)
    use = ~BASE[0, a, b].active if paused else np.ones(stop, bool)
    cut, limits = schedule(first, stop, SPEC["滚动"], span, SPEC["隔离"], trim)
    require(np.all(limits[1:, 1] <= cut[1:] - SPEC["隔离"]), "训练包含当前日")
    data = A["policies"][:, 0]
    split = np.searchsorted(data, [model, model + 1])
    ids, score = best_for_group(
        A["pnl"][scenario], A["active"][scenario], use, split, limits, SPEC["历史最少"]
    )
    return (scenario, params, model), ids[:, 0], score[:, 0]


def grid(workers):
    init()
    setup()
    times = np.asarray(STAMPS)
    np.testing.assert_array_equal(DATA[0][0][::24], times)
    with np.load(SCREEN / "screen.npz", allow_pickle=False) as pre:
        policies = pre["policies"]
        raw = pre["results"]
    n = len(policies)
    d = len(times)
    step = SPEC["滚动"]
    KEYS["stride"] = len(POOL["次数"]) * len(POOL["分位"])
    A["policies"] = policies
    shared("intent", (4, n, d * 24), np.int8)
    shared("pnl", (4, n, d, 2), np.float64)
    shared("active", (4, n, d, 2), np.bool_)
    start = time.monotonic()
    signals((0, 0))
    election((0, (180, 0, 0), 0))
    inputs = [(i, j) for i in range(4) for j in range(0, n, KEYS["stride"])]
    params = sorted({(p[0], p[1], p[3]) for p in SPEC["策略"]})
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        require(all(pool.map(signals, inputs, chunksize=4)), "存在计算缺口")
        training = A["pnl"][0, :, PARAMS["start"] : PARAMS["cut"]]
        np.testing.assert_allclose(np.nansum(training, axis=1), raw[:, :, 6], rtol=0, atol=1e-6)
        np.testing.assert_array_equal(np.sum(np.isnan(training), axis=1), raw[:, :, 3:6].sum(-1))
        print("复现全部候选首阶段", len(inputs), time.monotonic() - start, flush=True)
        tasks = [(i, method, k) for i in range(4) for method in params for k in range(10)]
        scored = {key: (indices, est) for key, indices, est in pool.map(election, tasks)}
    rows = []
    plans = {}
    for i, (a, b) in enumerate(SCENARIOS):
        for k, (span, paused, required, trim, width) in enumerate(SPEC["策略"]):
            cuts, ends = schedule(PARAMS["start"], d, step, span, SPEC["隔离"], trim)
            parts = [scored[i, (span, paused, trim), j] for j in range(width)]
            ix = np.stack([r[0] for r in parts], axis=1)
            weights = np.stack([r[1] for r in parts], axis=1)
            orders, durations, votes, winners = consensus(
                A["intent"][i], policies[:, 1].astype(np.int64), cuts, ix, weights, step, required
            )
            for length in (len(orders) // 3, 2 * len(orders) // 3):
                early = consensus(
                    A["intent"][i, :, :length],
                    policies[:, 1].astype(np.int64),
                    cuts,
                    ix,
                    weights,
                    step,
                    required,
                )
                np.testing.assert_array_equal(early[0], orders[:length])
            name = f"{k}-{a}-{b}"
            plans[name] = np.stack([orders, durations, votes, winners])
            for j, at in enumerate(cuts):
                for m in range(width):
                    if ix[j, m] < 0:
                        continue
                    rows.append(
                        [
                            a,
                            b,
                            k,
                            int(times[at]),
                            int(times[ends[j, 0]]),
                            int(times[ends[j, 1]]),
                            m,
                            int(ix[j, m]),
                            weights[j, m],
                        ]
                    )
            PROPOSALS[k, a, b] = expand_intents(orders, durations, CUTS[a], 20)
    return rows, plans


def main(workers):
    t = time.monotonic()
    meta = verified()
    if meta is None:
        return
    rows, plans = grid(workers)
    ready = time.monotonic()
    print("完成按周选择", len(rows), ready - t, flush=True)
    jobs = [
        (e, a, b, 2, k, kind)
        for e in (0, 1)
        for a, b in SCENARIOS
        for k, kind in [(-1, 0), *((j, 2) for j in range(len(SPEC["策略"])))]
    ]
    out = simulate_grid(jobs, workers, OUTPUT)
    write_csv(
        OUTPUT / "training.csv",
        ["名单", "剔除", "方法", "生效", "开始", "训练截止", "类别", "候选", "得分"],
        rows,
    )
    np.savez_compressed(OUTPUT / "intents.npz", **plans)
    for name in ("training.csv", "intents.npz"):
        out["files"][name] = digest(OUTPUT / name)
    frozen(OUTPUT / "proof.json", {**meta, **out, "prep": ready - t, "elapsed": time.monotonic() - t})
    print("完成", out["tested"], out["windows"], out["passed"], out["longConfirm"], time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
