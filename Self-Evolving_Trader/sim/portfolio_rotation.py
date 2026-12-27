from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from sim.entry_filter import EntrySignals, first_signal
from sim.holding_filter import HoldingRules, InterestHistory, reconsider


@dataclass(frozen=True)
class RiskRule:
    window: int
    fall: float
    policy: Literal["disabled", "freeze", "opening", "rebound", "increment"]
    fraction: float


@dataclass(frozen=True)
class RiskSignal:
    warning: np.ndarray
    drop: np.ndarray
    gap: np.ndarray


@dataclass(frozen=True)
class TargetHistory:
    filtered: np.ndarray
    persistent: np.ndarray
    expansion: np.ndarray
    blocked: np.ndarray
    persistent_exit: np.ndarray
    expansion_exit: np.ndarray


def selected_targets(times, entries: EntrySignals, history: InterestHistory, policy: HoldingRules):
    original = entries.without_filter
    shape = original.shape
    if original.ndim != 2 or not np.isfinite(original).all() or len(original) != len(times):
        raise ValueError("目标仓位与信号时间不一致")
    for flag in [entries.position_warning, entries.pressure_warning]:
        if flag.shape != shape or flag.dtype != np.bool_:
            raise ValueError("入场条件与原始信号错位")
    first, blocked = first_signal(
        original, entries.position_warning | entries.pressure_warning, policy.stride
    )
    filtered = np.where(blocked, 0.0, original)
    active = replace(entries, targets=filtered, blocked=blocked, first=first)
    persistent = reconsider(times, active, history, replace(policy, selection="persistent"))
    expansion = reconsider(times, active, history, replace(policy, selection="expansion"))
    return TargetHistory(
        filtered, persistent.targets, expansion.targets, blocked, persistent.excluded, expansion.excluded
    )


def combine_targets(plans, period, interval):
    if (
        type(period) is not int
        or type(interval) is not int
        or not 1 <= interval <= period
        or period % interval
    ):
        raise ValueError("更新间隔必须整除各组调仓周期")
    if plans.ndim != 2 or not plans.size or not np.isfinite(plans).all():
        raise ValueError("组合目标必须具有连续的时间和合约维度")
    if np.any(abs(plans).sum(axis=1) > 1.0 + 1.0e-8):
        raise ValueError("信号总额超过资金预算")
    groups = period // interval
    combined = np.zeros_like(plans, dtype=np.float64)
    # 尚未开始的组保留其现金份额，不能按已启动组数放大。
    for lag in range(0, min(period, len(plans)), interval):
        combined[lag:] += plans[: len(plans) - lag] / groups
    return combined


def validate_rule(rule):
    if type(rule.window) is not int or rule.window < 1 or not 0.0 < rule.fall < 1.0:
        raise ValueError("回落窗口或触发比例无效")
    if (
        rule.policy not in ("disabled", "freeze", "opening", "rebound", "increment")
        or not 0.0 <= rule.fraction <= 0.25
    ):
        raise ValueError("空头约束或预算比例无效")


def observe_risk(times, prices, decision, rule):
    validate_rule(rule)
    if (
        decision % 3600
        or times.ndim != 1
        or len(times) != rule.window + 1
        or times[-1] + 7200 != decision
        or not np.all(np.diff(times) == 3600)
    ):
        raise ValueError("回撤观测必须以决策前一小时已结束的行情截止")
    if (
        prices.ndim != 2
        or not prices.size
        or len(times) != len(prices)
        or not np.all(np.isfinite(prices) & (prices > 0.0))
    ):
        raise ValueError("窗口内的收盘价不完整")
    peak = prices.max(axis=0)
    gap = peak - prices[-1]
    drop = 1.0 - prices[-1] / peak
    return RiskSignal((drop >= rule.fall) & (rule.policy != "disabled"), drop, gap)


def limit_short(held, proposed, price, step, minimum, budget, signal, rule):
    validate_rule(rule)
    size = held.shape
    if (
        held.ndim != 1
        or not held.size
        or any(
            a.shape != size for a in (proposed, price, step, minimum, signal.drop, signal.gap, signal.warning)
        )
    ):
        raise ValueError("合约持仓与风险信号的维度不符")
    if not 0.0 < budget < np.inf or not all(
        np.isfinite(a).all() for a in (held, proposed, price, step, minimum, signal.drop, signal.gap)
    ):
        raise ValueError("价格、仓位或可用资金无效")
    if (
        any(np.any(a <= 0.0) for a in (step, price, minimum))
        or np.any(signal.gap < 0.0)
        or not np.all((signal.drop >= 0.0) & (signal.drop < 1.0))
    ):
        raise ValueError("交易单位、价格或回落幅度无效")
    if (
        signal.warning.dtype != np.bool_
        or not np.array_equal(signal.warning, (signal.drop >= rule.fall) & (rule.policy != "disabled"))
        or np.any(signal.warning & (signal.gap <= 0.0))
    ):
        raise ValueError("风险记录与限制条件不一致")
    if any(np.any(abs(np.rint(a / step) - a / step) > 1.0e-5) for a in (held, proposed)):
        raise ValueError("仓位不符合合约数量步长")
    old = np.maximum(-held, 0.0)
    bound = old
    if rule.policy == "opening":
        bound = np.where(old > 0.0, old, budget * rule.fraction / price)
    elif rule.policy in ("rebound", "increment"):
        bound = np.divide(
            budget * rule.fraction, signal.gap, out=np.zeros_like(price, dtype=float), where=signal.gap > 0.0
        )
        if rule.policy == "increment":
            bound = np.maximum(old, bound)
    limit = np.floor(bound / step + 1.0e-9) * step
    qty = np.minimum(np.maximum(-proposed, 0.0), limit)
    reduced = np.where(qty < minimum, 0.0, -qty)
    return np.where(signal.warning & (proposed < 0.0), reduced, proposed)
