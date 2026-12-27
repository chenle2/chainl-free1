from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from sim.entry_filter import EntrySignals


@dataclass(frozen=True)
class InterestHistory:
    time: np.ndarray
    log_quantity: np.ndarray


@dataclass(frozen=True)
class HoldingRules:
    stride: int
    threshold: float
    hours: int
    increase: float
    consecutive: int
    selection: Literal["expansion", "persistent"]


@dataclass(frozen=True)
class HoldingPlan:
    targets: np.ndarray
    matching_exposure: np.ndarray
    opposing: np.ndarray
    interest_change: np.ndarray
    conflict_count: np.ndarray
    triggered: np.ndarray
    excluded: np.ndarray


def expansion_rule():
    return HoldingRules(6, 0.75, 24, 0.05, 2, "expansion")


def interest_change(decisions, history, targets, rules):
    if rules.selection not in ("expansion", "persistent"):
        raise ValueError("未知的持仓退出条件")
    if any(type(x) is not int or x < 1 for x in (rules.stride, rules.hours, rules.consecutive)):
        raise ValueError("调仓间隔、观察时长和连续次数必须为正整数")
    if not 0 < rules.threshold <= 3 or not np.isfinite(rules.increase) or rules.increase < 0:
        raise ValueError("持仓分数或增仓阈值无效")
    if (
        decisions.ndim != 1
        or not decisions.size
        or np.any(decisions % 3600)
        or not np.all(np.diff(decisions) == 3600)
    ):
        raise ValueError("持仓复查应按整点连续排列")
    if (
        targets.ndim != 2
        or len(targets) != len(decisions)
        or not targets.shape[1]
        or not np.isfinite(targets).all()
    ):
        raise ValueError("开仓目标与调仓时段不一致")
    n, m = targets.shape
    q = history.log_quantity
    if q.shape != (n + rules.hours, m) or np.isinf(q).any():
        raise ValueError("未平仓量数据维度或数值无效")
    if (
        history.time.shape != (len(q),)
        or not np.all(np.diff(history.time) == 3600)
        or not np.array_equal(history.time[-n:] + 7200, decisions)
    ):
        raise ValueError("未平仓量时间未按决策截止时刻对齐")
    with np.errstate(over="ignore"):
        change = np.expm1(q[-n:] - q[:n])
    if np.isinf(change).any():
        raise ValueError("未平仓量变化超出有效范围")
    return change


def spread_reductions(requested, kept):
    result = np.zeros_like(requested, dtype=np.float64)
    for sign in (1.0, -1.0):
        gross = np.maximum(requested * sign, 0.0)
        target = np.maximum(kept * sign, 0.0).sum(axis=1, keepdims=True)
        total = gross.sum(axis=1, keepdims=True)
        factor = np.divide(target, total, out=np.zeros_like(target, dtype=np.float64), where=total > 0.0)
        result += sign * gross * factor
    return result


def reconsider(decisions, entry: EntrySignals, history: InterestHistory, rules: HoldingRules):
    requested = entry.targets
    growth = interest_change(decisions, history, requested, rules)
    score = entry.position_score
    if score.shape != requested.shape or not np.isfinite(score).all():
        raise ValueError("头部账户持仓分数与开仓目标不匹配")
    conflicts = np.zeros(requested.shape, dtype=np.int32)
    newly = np.zeros(requested.shape, dtype=bool)
    blocked = np.zeros_like(newly)
    opposing = np.sign(requested) * score < -rules.threshold
    for i in range(rules.stride, len(requested)):
        prev = i - rules.stride
        continuing = requested[i] * requested[prev] > 0.0
        active = continuing & opposing[i]
        conflicts[i] = np.where(active, conflicts[prev] + 1, 0)
        if rules.selection == "expansion":
            trigger = active & (growth[i] > rules.increase)
        else:
            trigger = conflicts[i] >= rules.consecutive
        inherited = continuing & blocked[prev]
        newly[i] = trigger & ~inherited
        blocked[i] = inherited | trigger
    actual = np.where(blocked, 0.0, requested)
    control = spread_reductions(requested, actual)
    return HoldingPlan(actual, control, opposing, growth, conflicts, newly, blocked)
