from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_conditional_opportunity import OUTPUT as FORECAST
from pilot_matched_context import market
from pilot_rolling_scores import history
from pressure_audit import HOME

from sim.confirmed_opportunity_filters import confirmation, matched_indices
from sim.context_library import interval
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.opportunity_screen import (
    contexts,
    cutoffs,
    inspect_days,
    openings,
    select_candidates,
    top_signal,
)
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "entry-confirmation-253"
PLAN = OUTPUT.with_suffix(".json")
KEY = "2376a7f2fc60e3113673c2b1695630f7a4dd07d0097569b6d2991dcaa926984f"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {
        "plan": KEY,
        "script": digest(Path(__file__)),
        "model": digest(Path("sim/confirmed_opportunity_filters.py")),
    }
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


DATA = {}
PARAMS = {}
NAMES = [
    "尝试",
    "未成交",
    "成交",
    "强平",
    "缺价",
    "未结清",
    "合计",
    "盈利日",
    "最差日",
    "最佳日",
    "达标日",
    "最长",
    "前段",
    "中段",
    "后段",
    "完整日",
]


def init():
    spec = read(FORECAST.with_suffix(".json"))["design"]
    require(spec["模型"] == SPEC["模型"] and spec["期限"] == SPEC["期限"], "评分方法不符")
    for alt in (0, 1):
        tag = f"scores-{alt}.npy"
        require(digest(FORECAST / tag) == read(FORECAST / "proof.json")["arrays"][tag], "预测版本不一致")
        scores = np.load(FORECAST / tag, mmap_mode="r", allow_pickle=False)
        clock, values, status = history(alt, SPEC["杠杆"])
        window = interval(market(alt, "clock"), SPEC["偏移"])
        names = market(alt, "symbols")[window]
        x = market(alt, "x")[window].reshape(len(clock), 40, -1)
        fixed = contexts(x, SPEC["高波动"])
        valid = [np.concatenate([fixed, confirmation(scores[:, :, :, slot], x, 10000)]) for slot in range(3)]
        require(
            scores.shape == (len(clock), 40, len(SPEC["模型"]), 3) and len(valid[0]) == len(SPEC["状态"]),
            "时序或维度不符",
        )
        DATA[alt] = (clock, scores, valid, np.zeros(names.shape, bool), names == SPEC["排除"], values, status)
    a, b = (int(np.searchsorted(clock, SPEC[name])) for name in ["首日", "切分"])
    require(a % 24 == b % 24 == 0 and clock[a] == SPEC["首日"] and clock[b] == SPEC["切分"], "切分未按日界")
    PARAMS.update(start=a // 24, cut=b // 24, end=len(clock) // 24)


def proposals(alt, ban, model, hold, side, kind):
    data = DATA[alt]
    index = SPEC["期限"].index(hold)
    score = data[1][:, :, model, index]
    group = data[2][index][kind]
    best, ticket = top_signal(score, group, data[3 + ban], side)
    levels = cutoffs(best, np.array(SPEC["分位"], dtype=float), SPEC["历史"], SPEC["门槛"])
    return best, ticket, levels


def selected(alt, ban, policy):
    m, h, side, category = map(int, policy[:4])
    best, orders, levels = proposals(alt, ban, m, h, side, category)
    column = SPEC["分位"].index(float(policy[4]))
    positions = openings(best, orders, levels[:, column], h, int(policy[5]))
    positions[: PARAMS["start"] * 24] = 0
    return positions


def measure(vector, horizon, alt, a, b):
    slot = SPEC["期限"].index(horizon)
    data = DATA[alt]
    return inspect_days(vector, data[5], data[6], slot, a, b, SPEC["日目标"], SPEC["日损"])


def scan(job):
    _m, h, _side, _kind = job
    best, orders, limits = proposals(0, 0, *job)
    trials = []
    for col, q in enumerate(SPEC["分位"]):
        for count in SPEC["次数"]:
            vector = openings(best, orders, limits[:, col], h, count)
            measurements = measure(vector, h, 0, PARAMS["start"], PARAMS["cut"])
            trials.append(([*job, q, count], measurements))
    return trials


def replay_choice(job):
    k, alt, ban, policy = job
    x = selected(alt, ban, policy)
    prev = measure(x, int(policy[1]), alt, PARAMS["start"], PARAMS["cut"])
    future = measure(x, int(policy[1]), alt, PARAMS["cut"], PARAMS["end"])
    return (k, alt, ban), x, prev, future


def main(workers):
    t = time.monotonic()
    meta = verified()
    if meta is None:
        return
    init()
    jobs = [
        (m, h, side, g)
        for m in range(len(SPEC["模型"]))
        for h in SPEC["期限"]
        for side in SPEC["方向"]
        for g in range(len(SPEC["状态"]))
    ]
    scan(jobs[0])
    ready = time.monotonic()
    print("对齐小时", len(DATA[0][0]), PARAMS, len(jobs), ready - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        trials = [r for group in pool.map(scan, jobs, chunksize=2) for r in group]
        policies = np.array([v[0] for v in trials])
        measurements = np.stack([v[1] for v in trials])
        picked, eligible, rank = select_candidates(measurements, policies, SPEC["最低成交"])
        (primary,) = np.flatnonzero((policies == SPEC["主项"]).all(1))
        selected_ids = matched_indices(policies, picked + [int(primary)])
        require(len(selected_ids) > 0, "无可复核规则")
        holdout = time.monotonic()
        tests = [(i, a, b, policies[i]) for i in selected_ids for a in (0, 1) for b in (0, 1)]
        results = list(pool.map(replay_choice, tests))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    records = []
    paths = {}
    for (k, a, b), x, earlier, later in results:
        if not a and not b:
            np.testing.assert_array_equal(earlier, measurements[k])
        paths[f"{k}-{a}-{b}"] = x
        for e in (0, 1):
            for part, block in enumerate([earlier, later]):
                records.append([k, *policies[k], a, b, e, part, *block[e]])
    cols = ["方法", "持有", "方向", "情境", "分位", "上限"]
    write_csv(OUTPUT / "selected.csv", ["索引", *cols, "名单", "剔除", "环境", "阶段", *NAMES], records)
    np.savez_compressed(
        OUTPUT / "screen.npz", policies=policies, results=measurements, usable=eligible, rank=rank
    )
    np.savez_compressed(OUTPUT / "entries.npz", clock=DATA[0][0], **paths)
    files = {k: digest(OUTPUT / k) for k in ("screen.npz", "selected.csv", "entries.npz")}
    frozen(
        OUTPUT / "proof.json",
        {
            **meta,
            "files": files,
            "primary": int(primary),
            "chosen": picked,
            "tested": len(trials),
            "eligible": int(eligible.sum()),
            "splits": PARAMS,
            "prepare": ready - t,
            "screen": holdout - ready,
            "elapsed": time.monotonic() - t,
        },
    )
    print("完成初筛", len(trials), int(eligible.sum()), len(picked), holdout - ready, time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
