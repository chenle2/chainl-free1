from __future__ import annotations

import numpy as np

from .portfolio_rotation import combine_targets


def recover(target, period):
    if target.ndim != 2 or not len(target) or period < 3 or not np.isfinite(target).all():
        raise ValueError("信号序列不完整")
    groups = period * np.diff(target, axis=0, prepend=np.zeros_like(target[:1]))
    for k in range(period):
        groups[k::period] = np.cumsum(groups[k::period], axis=0)
    if np.max(abs(groups)) > 0.2500001 or np.max(abs(groups).sum(axis=1)) > 1.0000001:
        raise ValueError("原始信号超过输入上限")
    groups[abs(groups) < 1e-11] = 0.0
    require_budget = np.maximum(1.0, abs(groups).sum(axis=1, keepdims=True))
    groups /= require_budget
    rebuilt = combine_targets(groups, period, 1)
    if not np.allclose(rebuilt, target, rtol=0, atol=1e-8):
        raise ValueError("合成权重与原始目标不一致")
    return groups


def predict(matrix, spans, period):
    signals = np.zeros((7, *matrix.shape), dtype=matrix.dtype)
    for start, end in spans:
        if start == end:
            continue
        current = matrix[start:end]
        latest = recover(current, period)
        lagged = np.concatenate([np.zeros((period - 1, matrix.shape[1])), latest])
        old = lagged[: len(current)]
        other = lagged[1 : len(current) + 1]
        second, third = lagged[period - 2 : -1], lagged[period - 3 : -2]
        same = current * latest > 0
        next_one = current + (latest - old) / period
        next_two = next_one + (latest - other) / period
        mean = (latest + second + third) / 3
        previous = np.concatenate([np.zeros_like(current[:1]), current[:-1]])
        aligned = same & (current * second > 0) & (current * third > 0)
        signals[1, start:end] = np.where(same, next_one, 0)
        signals[2, start:end] = np.where(mean * current > 0, current + (mean - old) / period, 0)
        signals[3, start:end] = 2 * current - previous
        signals[4, start:end] = np.where(same, next_two, 0)
        signals[5, start:end] = np.where(aligned, next_one, 0)
        signals[6, start:end] = np.where(same & (current < 0), next_one, 0)
    return signals


def crossing(proposed, estimates, spans, floor, unit):
    if proposed.shape != estimates.shape or floor.shape != (len(spans), proposed.shape[1]):
        raise ValueError("最低金额条件不一致")
    eligible = proposed * estimates > 0
    for m, (first, last) in enumerate(spans):
        eligible[first:last] &= abs(estimates[first:last]) * unit >= floor[m]
    return eligible


def outcomes(opened, preferred, spans, delay):
    if delay <= 0 or opened.shape != preferred.shape:
        raise ValueError("事后验证时点无效")
    counts = np.zeros(4, dtype=np.int64)
    for first, last in spans:
        if last - first <= delay:
            continue
        orders = opened[first : last - delay]
        future = preferred[first + delay : last]
        counts += (
            np.count_nonzero(orders),
            (orders * future > 0).sum(),
            (orders * future < 0).sum(),
            np.count_nonzero((orders != 0) & (future == 0)),
        )
    if counts[0] != counts[1:].sum():
        raise ValueError("预测分类缺失")
    return counts
