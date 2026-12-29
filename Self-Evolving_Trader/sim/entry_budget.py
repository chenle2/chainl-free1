from __future__ import annotations

import numpy as np


def reserve(rank, chosen, held, minimum, spans, threshold, unit, base, slope, mode):
    if rank.shape != chosen.shape or rank.shape != held.shape or minimum.shape != (len(spans), rank.shape[1]):
        raise ValueError("开仓候选与合约限制不匹配")
    if not 0 < threshold < 0.25 or mode not in range(1, 7) or not 0 < base < base + slope * 0.25 <= 0.25:
        raise ValueError("递补条件不合法")
    count = np.count_nonzero(chosen, axis=1, keepdims=True)
    free = count == 0 if mode == 2 else count < 2
    magnitude = np.abs(rank)
    valid = (magnitude >= threshold) & np.isfinite(magnitude) & (chosen == 0) & free
    if mode == 4:
        valid &= rank < 0
    if mode == 5:
        valid &= rank > 0
    if mode == 6:
        valid &= held * rank > 0
    for j, (first, last) in enumerate(spans):
        valid[first:last] &= magnitude[first:last] * unit < minimum[j]
        if mode == 3:
            valid[first : min(last, first + 2)] = False
            if last - first <= 2:
                continue
            direction = np.sign(rank[first + 2 : last])
            for lag in (1, 2):
                previous = rank[first + 2 - lag : last - lag]
                valid[first + 2 : last] &= previous * direction >= threshold
    return np.where(valid, np.sign(rank) * (base + slope * magnitude), 0.0)


def combine(rank, chosen, eligible, proposed, priority):
    tradable = np.take_along_axis(eligible != 0, priority, axis=1)
    keep = tradable & (tradable.cumsum(axis=1) == 1)
    added = np.zeros_like(tradable)
    np.put_along_axis(added, priority, keep, axis=1)
    original = chosen != 0
    if np.any((added & original) | (added & (proposed * rank <= 0))):
        raise ValueError("递补方向与原始仓位冲突")
    if (np.count_nonzero(added | original, axis=1) > 2).any():
        raise ValueError("超出仓位数量限制")
    before = np.take_along_axis(original, priority, axis=1)
    if ((keep.cumsum(axis=1) > 0) & before).any():
        raise ValueError("新增目标先于原目标使用预算")
    return np.where(original, rank, np.where(added, proposed, 0.0)), added
