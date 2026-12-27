from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ExitRule:
    history_hours: int
    quantile: float
    participation: float
    execution_delay: int
    working_minutes: int
    lead_hours: int
    ordinary_hours: int
    pace: int


@dataclass(frozen=True)
class ExitPlan:
    target: np.ndarray
    restricted: np.ndarray
    newly_restricted: np.ndarray
    remaining_hours: int
    side_capacity: np.ndarray


def exit_rule(delay, participation):
    return ExitRule(168, 0.25, participation, delay, 15, 168, 6, 2)


def estimate_capacity(ticks, quantity, decision, step, policy):
    n = policy.history_hours
    interval = policy.working_minutes
    lag = policy.execution_delay
    if type(n) is not int or n < 1 or not 0 < policy.participation <= 1.0 or not 0 <= policy.quantile <= 1.0:
        raise ValueError("历史小时数、参与率或容量分位数无效")
    if (
        type(lag) is not int
        or lag < 0
        or lag % 60
        or type(interval) is not int
        or not 1 <= interval <= 60 - lag // 60
    ):
        raise ValueError("延迟与执行时段应落在同一完整小时")
    if step.ndim != 1 or not len(step) or not np.all(np.isfinite(step) & (step > 0.0)):
        raise ValueError("合约交易步长不完整")
    if decision % 3600 or not np.array_equal(
        ticks, np.arange(decision - 3600 * (n + 1), decision - 3600, 60)
    ):
        raise ValueError("分钟记录未按信息截止时点对齐")
    if quantity.shape != (n * 60, len(step), 2) or np.any(quantity < 0.0) or not np.isfinite(quantity).all():
        raise ValueError("成交量应包含每个合约每分钟的卖出和买入数量")
    offset = lag // 60
    window = quantity.reshape(n, 60, len(step), 2)[:, offset : offset + interval]
    lots = np.floor(window * policy.participation / step[None, None, :, None] + 1.0e-9)
    amount = (lots * step[None, None, :, None]).sum(axis=1)
    return np.quantile(amount, policy.quantile, axis=0)


def exit_targets(decision, deadline, held, requested, restricted, step, minimum, capacities, policy):
    if decision % 3600 or deadline % 3600 or deadline <= decision:
        raise ValueError("平仓时刻必须在当前决策整点之后")
    if not all(type(x) is int for x in (policy.ordinary_hours, policy.lead_hours, policy.pace)):
        raise ValueError("退出时段与执行速度必须为整数")
    if not 1 <= policy.ordinary_hours <= policy.lead_hours or policy.pace < 1:
        raise ValueError("退出窗口与分批速度无效")
    if (
        held.ndim != 1
        or not len(held)
        or any(q.shape != held.shape for q in (requested, restricted, step, minimum))
    ):
        raise ValueError("持仓、委托数量和交易单位未对齐")
    if (
        restricted.dtype != np.bool_
        or capacities.shape != (len(held), 2)
        or not np.all(np.isfinite(capacities) & (capacities >= 0.0))
    ):
        raise ValueError("双向成交能力或先前的退出标记无效")
    if (
        not all(np.isfinite(v).all() for v in (held, requested, step, minimum))
        or np.any(step <= 0.0)
        or np.any(minimum <= 0.0)
    ):
        raise ValueError("数量或交易单位无效")
    for value in (held, requested):
        if np.any(abs(value / step - np.rint(value / step)) > 1.0e-5):
            raise ValueError("持仓或委托不符合最小步长")
    remaining = (deadline - decision) // 3600
    indices = np.arange(len(held))
    previous = capacities[indices, (held < 0).astype(int)]
    upcoming = capacities[indices, (requested < 0).astype(int)]
    alarm = (abs(held) > previous * remaining / policy.pace) | (
        abs(requested) > upcoming * remaining / policy.pace
    )
    # 持仓已经缩小会导致警告消失，换月前保留首次触发结果。
    locked = restricted | (alarm & (remaining <= policy.lead_hours))
    reduce = locked | (remaining <= policy.ordinary_hours)
    pace = np.where(locked, policy.pace, 1)
    units = np.rint(np.abs(held) / step).astype(np.int64)
    left = np.maximum(0, units - (units * pace + remaining - 1) // remaining) * step
    unsold = np.where((held * requested > 0.0) & (left >= minimum), np.minimum(abs(requested), left), 0.0)
    target = np.where(reduce, np.sign(held) * unsold, requested)
    return ExitPlan(target, locked, locked & ~restricted, remaining, capacities.copy())
