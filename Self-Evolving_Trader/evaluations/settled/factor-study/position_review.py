from __future__ import annotations

import numpy as np
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from sim.basket import utc, timestamp
from sim.rate_audit import write_csv
from sim.rate_fit import month_edges
from sim.engine import ExecutionCosts
from iteration_study import matched, STUDY
from schedule_study import execute


TARGETS = (
    "confirmation.confirm-adaptive-6h-direction-first-selloff-momentum",
    "aligned.ridge-short",
    "aligned.growth-mix",
    "adaptive.adaptive-direction-blend-volatility",
    "original.equal-short",
)


def danger(context, slots, positions):
    features = {k: context.matrix[slots, j, None] for j, k in enumerate(context.labels)}
    state = features["market_6"]
    spread = features["breadth_6"]
    side = np.sign(positions)
    flow = context.imbalance[slots]
    daily = context.relative[slots]
    funding = context.funding[slots]
    adverse = side * daily < -0.85
    aggressive = side * flow < -0.025
    moving = adverse & aggressive
    carry = (side * funding > 5.0) & (side * daily < -0.4)
    rising = (context.interest[slots] > 5.0) & context.availability[slots, :, 1]
    pushing = side * context.premium[slots] < -8.0
    concentration = abs(positions) > 0.15
    directional = (side * state < -0.85) & (
        (side * spread < -0.15) | (side * features["aggression"] < -0.025)
    )
    climbing = side * daily > 1.5
    hot = context.activity[slots] > 0.65
    return {
        "局部逆向": moving,
        "个别合约与资金费": moving | carry,
        "大仓逆向": moving & concentration,
        "逆向增仓": rising & adverse,
        "量增价逆": hot & adverse,
        "溢价与逆向成交": pushing & aggressive,
        "短时普遍逆向": directional,
        "极端逆向": directional & (features["relative_risk"] > 1.35),
        "顺势冲高": climbing & hot,
        "资金费异常": carry,
    }


def variants(ctx, current, first, lag):
    times = np.arange(first, len(ctx.clock))
    slots = times - 1 - lag
    base = times % 6 == first % 6
    raw = current[first - 1 - lag :: 6]
    weights = np.repeat(raw, 6, axis=0)[: len(slots)]
    yield "原策略", "原计划", base, current
    risk = danger(ctx, slots, weights)
    for label, sides in risk.items():
        exposed = sides & (abs(weights) > 0.04)
        for recovery in ("下一整点", "信号解除", "定期复核"):
            if recovery == "下一整点":
                flagged = np.zeros_like(exposed)
                flagged[0] = exposed[0]
                flagged[1:] = exposed[1:] & (~exposed[:-1] | base[1:, None])
            elif recovery == "信号解除":
                flagged = exposed
            else:
                flagged = exposed.copy()
                for step in range(1, 6):
                    flagged[step::6] |= flagged[step - 1 : -1 : 6]
            changed = np.r_[False, np.any(flagged[1:] != flagged[:-1], axis=1)]
            order = current.copy()
            order[slots] = np.where(flagged, weights * 0.5, weights)
            yield label, recovery, base | changed, order


def simulate(bounds):
    start, end = bounds
    output = []
    for trial in matched(start, end, False):
        name = trial.profile.key
        if name not in TARGETS:
            continue
        for phase in range(6):
            sample = replace(trial, profile=replace(trial.profile, phase=phase))
            for lag in (1, 2):
                plan = sample.propose(lag)
                assert plan.stride == 6
                for label, recovery, active, target in variants(
                    sample.context, plan.prepared, plan.first, lag
                ):
                    for scenario, cost in (
                        (("正常", sample.profile.cost), ("成本升高", sample.higher))
                        if lag == 1
                        else (("信号晚一小时", sample.profile.cost),)
                    ):
                        reference = label == "原策略"
                        result, pnl = execute(
                            sample.market, target, plan.first, lag, active, 10000.0, cost, reference
                        )
                        output.append(
                            [
                                utc(start)[:7],
                                name,
                                phase,
                                scenario,
                                label,
                                recovery,
                                len(pnl),
                                *result.tolist(),
                                active.sum(),
                            ]
                        )
    print(utc(start)[:7], len(output), flush=True)
    return output


if __name__ == "__main__":
    import sys

    dates = month_edges(timestamp(sys.argv[1]), timestamp(sys.argv[2]))
    with ProcessPoolExecutor(max_workers=int(sys.argv[3]), mp_context=get_context("spawn")) as pool:
        rows = sum(pool.map(simulate, dates), [])
    write_csv(
        STUDY / "classification" / (sys.argv[4] + ".csv"),
        [
            "月份",
            "账户",
            "启动时点",
            "场景",
            "条件",
            "恢复",
            "时长",
            "收益",
            "回撤",
            "费用",
            "资金费",
            "笔数",
            "平均暴露",
            "失败时点",
            "最低压力净值",
            "负收益",
            "正收益",
            "检查次数",
        ],
        rows,
    )
    print(len(rows), sum(x[13] >= 0 for x in rows))
