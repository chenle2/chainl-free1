from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_flow_reversal import (
    BLOCKS,
    DAILY,
    INPUTS,
    INTENTS,
    account,
    allocation,
    calendar,
    proposals,
)
from pilot_flow_reversal import OUTPUT as BASE
from pressure_audit import HOME

from sim.feedback import require
from sim.flow_execution import excursion, trade_costs
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "flow-execution-204"
PLAN = OUTPUT.with_suffix(".json")
KEY = "5134ce628f3e54e422c1ecbd99563bb5ced9fe4418f58f30512364a6d1198255"
SPEC = read(PLAN)["design"]
CONTROL = {}


def setup():
    calendar()
    with np.load(BASE / "signals.npz", allow_pickle=False) as slots:
        for key, s in BLOCKS.items():
            proposals(key, s)
            np.testing.assert_array_equal(slots[f"{key[0]}-{key[1]}"], INTENTS[key])
    with np.load(BASE / "examples.npz", allow_pickle=False) as proof:
        daily = proof["daily"]
        for i, (env, ban, mode) in enumerate(proof["profiles"]):
            if not ban:
                CONTROL[int(env), int((mode - 2) // 2)] = daily[i, 0]
    require(len(CONTROL) == 18, "历史对照数不符")


def analyze(job):
    env, mode = job
    standard = allocation(env, 0, 2 * mode + 2)
    logs = []
    future = []
    for key in BLOCKS:
        if key[1]:
            continue
        a = INPUTS[int(standard[8]), 203, key]
        metadata, values = excursion(a[0], a[1], a[4], a[3], a[6], a[7], standard, 12, SPEC["期间"], 28800)
        valid = (metadata[:, 0] >= SPEC["起点"]) & (metadata[:, 0] < SPEC["起点"] + SPEC["天数"] * 86400)
        logs.append(metadata[valid])
        future.append(values[valid])
    gross = np.vstack(logs)
    branches = np.concatenate(future)
    prices = []
    for j, t in enumerate(SPEC["期间"]):
        for intraday in (0, 1):
            active = branches[:, j]
            keep = np.isfinite(active).all(axis=1) & np.isfinite(gross).all(axis=1)
            if intraday:
                keep &= active[:, 0] == 1
            selected = active[keep]
            if not len(selected):
                require(intraday and t == 24, "缺少同标的连续区间")
                prices.append([*job, t, intraday, len(gross), 0, *([None] * 12)])
                continue
            prices.append(
                [
                    *job,
                    t,
                    intraday,
                    len(gross),
                    len(selected),
                    *gross[keep, 7:].mean(0),
                    *selected[:, 1:].mean(0),
                    *np.median(selected[:, 1:], axis=0),
                    float(np.mean(selected[:, -1] > 0)),
                ]
            )
    records = []
    for code in range(len(SPEC["成本"])):
        settings = trade_costs(standard, code)
        outcome = np.zeros_like(CONTROL[job])
        for i, (a, b, scope) in enumerate(DAILY[0]):
            flag, _, days, _ = account(settings, 1, 203, 0, a, b, scope)
            r = days[0]
            outcome[i] = [flag, r[5], r[13] if not flag else np.nan, r[3], r[4], r[9]]
        if code == 0:
            np.testing.assert_array_equal(outcome, CONTROL[job])
        records.append(outcome)
    return prices, gross, branches, np.stack(records)


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "输入档案变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/flow_execution.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        previous = read(proof)
        require(
            all(previous[k] == s for k, s in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in previous["files"].items()),
            "验证结果变化",
        )
        return
    setup()
    jobs = [(e, mode) for e in SPEC["执行"] for mode in SPEC["模式"]]
    analyze(jobs[0])
    ready = time.monotonic()
    print("信号和结算复核", ready - t, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        results = list(pool.map(analyze, jobs))
    rows = [r for data in results for r in data[0]]
    fields = [
        "环境",
        "方案",
        "小时",
        "仅当日",
        "原计划",
        "可比时点",
        "决策到报价",
        "报价到均价",
        "附加摩擦",
        "报价基准",
        "决策基准",
        "双边成交",
        "扣费差额",
        "报价中值",
        "决策中值",
        "成交中值",
        "扣费中值",
        "正比例",
    ]
    require(all(len(r) == len(fields) for r in rows), "价格字段不足")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    write_csv(OUTPUT / "prices.csv", fields, rows)
    details = {}
    for (e, mode), (_, current, later, _) in zip(jobs, results, strict=True):
        details[f"{e}-{mode}-before"] = current
        details[f"{e}-{mode}-after"] = later
    np.savez_compressed(OUTPUT / "paths.npz", **details)
    daily = np.stack([r[3] for r in results])
    require(daily.shape == (len(jobs), len(SPEC["成本"]), SPEC["天数"], 6), "逐日数量错误")
    np.savez_compressed(OUTPUT / "daily.npz", jobs=np.array(jobs), grid=daily)
    files = {k: digest(OUTPUT / k) for k in ("prices.csv", "paths.npz", "daily.npz")}
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "reproduced": len(jobs) * SPEC["天数"],
            "prep": ready - t,
            "elapsed": time.monotonic() - t,
        },
    )
    print("原始天数", len(jobs) * SPEC["天数"], "价格对照", len(rows), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
