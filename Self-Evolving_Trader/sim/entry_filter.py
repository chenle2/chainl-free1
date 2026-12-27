from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from sim.position_overlay import (
    PositionInputs,
    WeightPolicy,
    distribute,
    factors,
    rebuild,
    stabilize,
    validate,
)
from sim.position_signals import standardized


@dataclass(frozen=True)
class FlowHistory:
    time: np.ndarray
    futures_total: np.ndarray
    futures_buy: np.ndarray
    spot_total: np.ndarray
    spot_buy: np.ndarray


@dataclass(frozen=True)
class EntryRules:
    overlay: WeightPolicy
    stride: int
    position_weight: float
    trend_weight: float
    risk_weight: float
    spot_weight: float
    position_cutoff: float
    flow_cutoff: float
    turnover_threshold: float
    spot_days: int


@dataclass(frozen=True)
class EntrySignals:
    targets: np.ndarray
    without_filter: np.ndarray
    first: np.ndarray
    blocked: np.ndarray
    position_warning: np.ndarray
    pressure_warning: np.ndarray
    position_score: np.ndarray
    derivative_flow: np.ndarray
    spot_flow: np.ndarray
    spot_intensity: np.ndarray
    rising: np.ndarray


def candidate():
    overlay = WeightPolicy(6, 0.5, 0.25, 1.0, 3.0, 6, 24, 0.12, 0.2, 0.5)
    return EntryRules(overlay, 6, 0.5, 0.75, 0.25, 0.375, 0.75, 0.05, 0.02, 3)


def aligned(inputs, volumes, policy):
    validate(inputs, policy.overlay)
    if (
        not isinstance(policy.stride, int)
        or policy.stride < 1
        or type(policy.spot_days) is not int
        or not 1 <= policy.spot_days <= 7
    ):
        raise ValueError("调仓间隔或成交额窗口无效")
    if not (
        0.0 < policy.position_cutoff <= 3.0
        and 0.0 < policy.flow_cutoff <= 1.0
        and 0.0 <= policy.turnover_threshold < 1.0
    ):
        raise ValueError("开仓或调仓阈值无效")
    if not all(
        0.0 <= term <= 2.0
        for term in (policy.position_weight, policy.trend_weight, policy.risk_weight, policy.spot_weight)
    ):
        raise ValueError("因子权重超出范围")
    n, m = inputs.original.shape
    if not np.array_equal(volumes.time, inputs.candles[-168 - n :]):
        raise ValueError("主动成交观测的币种时段不匹配")
    for total, buy in ((volumes.spot_total, volumes.spot_buy), (volumes.futures_total, volumes.futures_buy)):
        if total.shape != (168 + n, m) or buy.shape != total.shape:
            raise ValueError("成交数据维度无效")
        if np.isinf(total).any() or np.isinf(buy).any() or not np.array_equal(np.isnan(total), np.isnan(buy)):
            raise ValueError("成交总量与主动买入的缺失记录不匹配")
        if np.any(total < 0.0) or np.any(buy < 0.0) or np.any(buy - total > 1.0e-6):
            raise ValueError("主动成交量不在总量范围内")


def rolling(values, window):
    observed = np.isfinite(values)
    valid = np.cumsum(observed, axis=0)
    summed = np.cumsum(np.where(observed, values, 0.0), axis=0)
    right = np.arange(168, len(values))
    amount = summed[right] - summed[right - window]
    mask = (valid[right] - valid[right - window]) == window
    return np.where(mask, amount, np.nan)


def imbalance(total, buy):
    gross = rolling(total, 24)
    actual = rolling(2.0 * buy - total, 24)
    return np.divide(actual, gross, out=np.full_like(gross, np.nan), where=gross > 1.0e-9)


def demand(volumes, active, days):
    local = rolling(volumes.spot_total, 24 * days)
    weekly = rolling(volumes.spot_total, 168)
    ratio = np.log((1.0 + local) / (1.0 + weekly / (7.0 / days)))
    ok = np.isfinite(ratio) & active
    complete = ok & (2 * ok.sum(1) >= active.sum(1))[:, None]
    return np.clip(standardized(np.where(complete, ratio, np.nan)), -2.0, 2.0)


def first_signal(weights, blocked, stride):
    opening = np.zeros_like(weights, dtype=bool)
    inherited = np.zeros_like(opening)
    for phase in range(min(stride, len(weights))):
        values = weights[phase::stride]
        previous = np.vstack((np.zeros_like(values[:1]), values[:-1]))
        start = values * previous <= 0.0
        last = np.maximum.accumulate(np.where(start, np.arange(len(values))[:, None], 0), axis=0)
        inherited[phase::stride] = np.take_along_axis(blocked[phase::stride], last, axis=0)
        opening[phase::stride] = start & (values != 0.0)
    return opening, inherited


def ranked_positions(inputs, policy):
    participant, combined, hot = factors(inputs, policy.overlay)
    log_price = np.log(inputs.closes)
    square = np.cumsum(np.diff(log_price, axis=0, prepend=log_price[:1]) ** 2, axis=0)
    end = np.arange(len(log_price) - len(inputs.original), len(log_price))
    sigma = np.sqrt(np.maximum(0.0, (square[end] - square[end - 72]) / 72.0))
    usable = inputs.live[end] & inputs.live[end - 672]
    risk = np.clip(standardized(np.where(usable, sigma, np.nan)), -2.0, 2.0)
    strength = combined - participant + risk
    emphasis = (
        participant * policy.position_weight + strength * policy.trend_weight - risk * policy.risk_weight
    )
    stable = stabilize(inputs.original, policy.overlay)
    target = rebuild(stable, emphasis, replace(policy.overlay, sensitivity=1.0))
    chosen = np.where((target > 0.0) & hot, target * policy.overlay.retained, target)
    eligible = (target > 0.0) & ~hot
    remaining = np.where(eligible, target, 0.0)
    amount = np.maximum(target, 0.0).sum(1, keepdims=True)
    retained = np.where(hot, np.maximum(chosen, 0.0), 0.0).sum(1, keepdims=True)
    available = np.minimum(
        np.maximum(0.0, amount - retained), policy.overlay.asset_limit * eligible.sum(1, keepdims=True)
    )
    adjusted = distribute(remaining, available, policy.overlay.asset_limit)
    return np.where(eligible, adjusted, chosen), hot


def select_month(inputs: PositionInputs, volumes: FlowHistory, policy: EntryRules):
    aligned(inputs, volumes, policy)
    original, hot = ranked_positions(inputs, policy)
    intensity = demand(volumes, inputs.live[-len(inputs.decision) :], policy.spot_days)
    # 只对多头使用现货放量信号，保留原有空头的金额。
    trade = np.maximum(original, 0.0)
    bought = distribute(
        trade * np.exp(-policy.spot_weight * intensity),
        trade.sum(1, keepdims=True),
        policy.overlay.asset_limit,
    )
    proposed = np.where(original > 0.0, bought, original)
    derivatives = imbalance(volumes.futures_total, volumes.futures_buy)
    spot = imbalance(volumes.spot_total, volumes.spot_buy)
    side = np.sign(proposed)
    score = standardized(inputs.position_log_ratio - inputs.leader_log_ratio)
    position_warning = (side * score) < -policy.position_cutoff
    pressure_warning = (side * derivatives < -policy.flow_cutoff) & (side * spot < -policy.flow_cutoff)
    first, blocked = first_signal(proposed, position_warning | pressure_warning, policy.stride)
    weights = np.where(blocked, 0.0, proposed)
    if (
        not np.all(np.isfinite(weights))
        or np.any(np.abs(weights).sum(1) > 1.0 + 1.0e-8)
        or np.any(np.abs(weights) > policy.overlay.asset_limit + 1.0e-8)
        or np.any(inputs.original * weights < 0.0)
    ):
        raise ValueError("入场目标违反方向或资金约束")
    return EntrySignals(
        weights,
        proposed,
        first,
        blocked,
        position_warning,
        pressure_warning,
        score,
        derivatives,
        spot,
        intensity,
        hot,
    )
