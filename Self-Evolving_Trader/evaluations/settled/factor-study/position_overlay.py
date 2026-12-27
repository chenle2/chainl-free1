from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.position_signals import standardized


@dataclass(frozen=True)
class WeightPolicy:
    steps: int
    smoothing: float
    asset_limit: float
    sensitivity: float
    jump_limit: float
    fast_hours: int
    slow_hours: int
    fast_floor: float
    slow_floor: float
    retained: float


@dataclass(frozen=True)
class PositionInputs:
    decision: np.ndarray
    original: np.ndarray
    candles: np.ndarray
    closes: np.ndarray
    live: np.ndarray
    position_log_ratio: np.ndarray
    leader_log_ratio: np.ndarray
    market_log_ratio: np.ndarray


@dataclass(frozen=True)
class PositionTargets:
    original: np.ndarray
    trend: np.ndarray
    reduced: np.ndarray
    positioning: np.ndarray
    overheated: np.ndarray
    participation: np.ndarray
    score: np.ndarray


def validate(inputs, policy):
    times = inputs.decision
    prices = inputs.closes
    prior = inputs.original
    if (
        times.ndim != 1
        or len(times) == 0
        or not np.all(times % 3600 == 0)
        or not np.all(np.diff(times) == 3600)
    ):
        raise ValueError("决策时间未按整点连续排列")
    if inputs.candles.ndim != 1 or not np.all(np.diff(inputs.candles) == 3600):
        raise ValueError("小时行情时间不连续")
    if len(inputs.candles) < len(times) + 672 or not np.array_equal(
        inputs.candles[-len(times) :] + 7200, times
    ):
        raise ValueError("行情截止时间不符合一小时信息滞后或历史样本不足")
    if prices.ndim != 2 or prices.shape[0] != len(inputs.candles) or prices.shape != inputs.live.shape:
        raise ValueError("价格与合约可用状态不匹配")
    if not np.all((prices > 0) & np.isfinite(prices)) or inputs.live.dtype != np.bool_:
        raise ValueError("行情价格或合约可用标记无效")
    if prior.shape != (len(times), prices.shape[1]) or not np.isfinite(prior).all():
        raise ValueError("信号与决策样本不匹配")
    for value in (inputs.position_log_ratio, inputs.leader_log_ratio, inputs.market_log_ratio):
        if value.shape != prior.shape or np.isinf(value).any():
            raise ValueError("持仓指标与交易信号不匹配")
    if not (
        0.0 < policy.asset_limit <= 0.25 and 0.0 < policy.sensitivity <= 1.0 and 0.0 <= policy.retained <= 1.0
    ):
        raise ValueError("个币上限、打分权重或减仓比例不在有效范围内")
    if not (type(policy.steps) is int and policy.steps >= 1 and 0 <= policy.smoothing <= 1.0):
        raise ValueError("平滑窗口或比例无效")
    if not (
        type(policy.fast_hours) is type(policy.slow_hours) is int
        and 0 < policy.fast_hours < policy.slow_hours <= 504
    ):
        raise ValueError("涨速窗口无效")
    if not all(0.0 < v < np.inf for v in (policy.fast_floor, policy.slow_floor, policy.jump_limit)):
        raise ValueError("异常涨幅阈值无效")
    if np.any(abs(prior) > policy.asset_limit + 1.0e-9) or np.any(abs(prior).sum(1) > 1.0 + 1.0e-9):
        raise ValueError("原始仓位超出资金或单合约限额")


def distribute(preferences, amount, limit):
    remaining = preferences.copy()
    output = np.zeros_like(remaining)
    for _ in range(preferences.shape[1]):
        outstanding = np.maximum(0.0, amount - output.sum(axis=1, keepdims=True))
        target = outstanding * remaining / np.maximum(remaining.sum(1, keepdims=True), 1.0e-14)
        output += np.minimum(target, np.maximum(limit - output, 0.0))
        remaining[output >= limit - 1.0e-13] = 0.0
        if np.max(abs(amount - output.sum(axis=1, keepdims=True))) < 1.0e-10:
            return output
    if np.max(abs(amount - output.sum(1, keepdims=True))) > 1.0e-8:
        raise ValueError("未能按原同侧预算分配资金")
    return output


def stabilize(prior, policy):
    offsets = np.arange(1, len(prior) + 1)
    left = np.maximum(offsets - policy.steps, 0)
    total = np.vstack([np.zeros_like(prior[:1]), np.cumsum(prior, axis=0)])
    average = (total[offsets] - total[left]) / (offsets - left)[:, None]

    def smooth(sign):
        base = np.maximum(prior * sign, 0.0)
        gross = base.sum(1, keepdims=True)
        history = np.where(base > 0.0, np.maximum(average * sign, 0.0), 0.0)
        history *= np.minimum(1.0, gross / np.maximum(history.sum(1, keepdims=True), 1.0e-8))
        weight = policy.smoothing
        return base * (1.0 - weight) + weight * history, gross

    long, amount = smooth(1.0)
    short, _ = smooth(-1.0)
    w = distribute(long, amount, policy.asset_limit) - short
    w[abs(w) < 1.0e-11] = 0.0
    return w / np.maximum(abs(w).sum(axis=1, keepdims=True), 1.0)


def factors(inputs, policy):
    price = np.log(inputs.closes)
    index = np.arange(len(price) - len(inputs.original), len(price))
    increments = np.diff(price, axis=0, prepend=price[:1])
    square = np.cumsum(increments**2, axis=0)
    valid = inputs.live[index] & inputs.live[index - 672]

    def normalize(values):
        return np.clip(standardized(np.where(valid, values, np.nan)), -2.0, 2.0)

    risk = np.sqrt(np.maximum(1.0e-8, (square[index] - square[index - 144]) / 144.0))
    strength = normalize((price[index] - price[index - 672]) / (risk * np.sqrt(672.0)))
    volatility = normalize(np.sqrt(np.maximum(0.0, (square[index] - square[index - 72]) / 72.0)))
    position = inputs.position_log_ratio
    market = inputs.market_log_ratio
    leader = inputs.leader_log_ratio
    crowding = (normalize(position - market) + normalize(position - leader) - normalize(market)) / 3.0
    start = index - policy.slow_hours
    background = np.sqrt(np.maximum(0.0, (square[start] - square[start - 168]) / 168.0))

    def jump(hours, floor):
        return price[index] - price[index - hours] > np.maximum(
            floor, policy.jump_limit * background * np.sqrt(hours)
        )

    active = jump(policy.fast_hours, policy.fast_floor) | jump(policy.slow_hours, policy.slow_floor)
    return crowding, crowding + strength - volatility, active


def rebuild(weights, score, policy):
    long = np.maximum(weights, 0.0)
    short = np.maximum(-weights, 0.0)
    factor = np.exp(score * policy.sensitivity)
    positive = distribute(long * factor, long.sum(1, keepdims=True), policy.asset_limit)
    negative = distribute(short / factor, short.sum(1, keepdims=True), policy.asset_limit)
    return positive - negative


def allocate(inputs, policy):
    validate(inputs, policy)
    stable = stabilize(inputs.original, policy)
    position, combined, active = factors(inputs, policy)
    trend = rebuild(stable, combined, policy)
    adjusted = np.where((trend > 0.0) & active, trend * policy.retained, trend)
    available = (trend > 0.0) & ~active
    eligible = np.where(available, trend, 0.0)
    original = np.maximum(trend, 0.0).sum(1, keepdims=True)
    kept = np.where(active, np.maximum(adjusted, 0.0), 0.0).sum(1, keepdims=True)
    budget = np.minimum(
        np.maximum(original - kept, 0.0), policy.asset_limit * available.sum(1, keepdims=True)
    )
    reduced = np.where(available, distribute(eligible, budget, policy.asset_limit), adjusted)
    pressure = rebuild(stable, position, policy)
    for target in (trend, reduced, pressure):
        if (
            not np.isfinite(target).all()
            or np.any(target * inputs.original < 0.0)
            or np.any((target != 0.0) & (inputs.original == 0.0))
        ):
            raise ValueError("调整后出现错误方向或新增合约")
        if np.any(abs(target).sum(1) > 1.0 + 1.0e-8) or np.any(abs(target) > policy.asset_limit + 1.0e-9):
            raise ValueError("调整后的仓位超出资金约束")
    return PositionTargets(inputs.original, trend, reduced, pressure, active, position, combined)
