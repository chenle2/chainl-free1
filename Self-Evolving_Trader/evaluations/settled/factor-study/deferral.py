from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np

from sim.basket import timestamp, utc
from sim.rate_fit import month_edges
from sim.rate_audit import write_csv
from iteration_study import matched
from iteration_walk import checked, path_for
from schedule_profiles import execute
from calendar_execution import filters, HOME


def windows(uid, period, grid, raw, context, slot):
    weights = raw[slot]
    known = np.concatenate([np.zeros_like(weights[:1]), weights[:-1]], axis=0)
    nominal = np.sum(abs(known - weights), axis=1)
    transaction = nominal > 0.5
    direction = np.sign(weights - known)
    flow = context.imbalance[slot]
    pressure = np.sum(abs(known - weights) * np.where(direction * flow < -0.025, 1.0, 0.0), axis=1)
    ratio = pressure / np.maximum(nominal, 1.0e-8)
    opposed = (ratio > 0.6) & transaction
    high = context.matrix[slot, context.labels.index("relative_risk")] > 1.35
    quiet = context.matrix[slot, context.labels.index("relative_risk")] < 0.7
    yield "对照", np.zeros(len(grid), bool)
    yield "全部调仓", np.ones(len(grid), bool)
    yield "高换手", transaction
    yield "成交逆向", opposed
    yield "低波动高换手", quiet & transaction
    yield "高波动高换手", high & transaction
    for name, method, mask in filters(uid, period, grid):
        if method == "避开弱时段":
            yield name + "弱时段", mask


def shift(raw, first, lag, stride, block, postpone):
    start = first - 1 - lag
    horizon = len(raw) - first
    indices = np.arange(0, horizon, stride)
    slots = indices + start
    if postpone is not None and not 0 <= postpone < stride:
        raise ValueError("新旧委托时点重叠")
    when = indices + np.where(block, stride if postpone is None else postpone, 0)
    allowed = when < horizon
    if postpone is None:
        allowed &= ~block
    active = np.zeros(horizon, dtype=bool)
    active[when[allowed]] = True
    weights = np.zeros_like(raw)
    weights[when[allowed] + start] = raw[slots[allowed]]
    active[0] = True
    if not np.array_equal(weights[when[allowed] + start], raw[slots[allowed]]):
        raise ValueError("推迟调仓改变了目标权重")
    return weights, active


def run(bounds):
    a, b = bounds
    period = utc(a)[:7]
    rows = []
    for trial in matched(a, b, False):
        model = trial.profile
        baseline = checked(path_for(a) / (model.key + ".npz"))
        for lag in (1, 2):
            target = trial.propose(lag)
            stride = target.stride
            assert stride >= 3
            grid = target.hours[target.indices]
            for label, block in windows(
                model.key, period, grid, target.prepared, trial.context, target.slots
            ):
                for delay in (0,) if label == "对照" else (1, 2, None):
                    if delay is None and label == "全部调仓":
                        continue
                    raw, active = shift(target.prepared, target.first, lag, stride, block, delay)
                    for tier, condition, cost in (
                        [(0, "常规", model.cost), (1, "加成本", trial.higher)]
                        if lag == 1
                        else [(2, "延迟信号", model.cost)]
                    ):
                        values, path = execute(
                            trial.market,
                            raw,
                            target.first,
                            lag,
                            active,
                            np.inf if model.model.get("reinvest") else 10000.0,
                            cost,
                            delay == 0,
                            stride,
                        )
                        if delay == 0:
                            np.testing.assert_allclose(path, baseline.reference[tier], atol=1.0e-7, rtol=0)
                        rows.append(
                            [
                                model.key,
                                period,
                                condition,
                                label,
                                delay if delay is not None else -1,
                                len(path),
                                len(block),
                                int(block.sum()),
                                *values.tolist(),
                            ]
                        )
    print(period, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    groups = month_edges(timestamp("2024-01-01"), timestamp("2026-12-25"))
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as pool:
        rows = sum(pool.map(run, groups), [])
    write_csv(
        HOME / "deferral.csv",
        [
            "账户",
            "月",
            "情景",
            "门槛",
            "延迟",
            "时长",
            "调仓点",
            "符合条件",
            "净收益",
            "回撤",
            "费用",
            "资金费",
            "笔数",
            "敞口",
            "耗尽",
            "最低估值",
            "负收益",
            "正收益",
        ],
        rows,
    )
    print(len(rows), sum(r[14] >= 0 for r in rows))
