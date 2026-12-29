from __future__ import annotations

import numpy as np

from .feedback import require


def same_side_rank(values, minimum):
    require(
        values.ndim == 3 and values.shape[-1] == 2 and 1 <= minimum <= values.shape[1], "预测矩阵宽度错误"
    )
    available = np.isfinite(values)
    counts = available.sum(1, keepdims=True)
    result = np.zeros(values.shape)
    for j in range(values.shape[1]):
        peer = values[:, j : j + 1, :]
        result += ((values > peer) + 0.5 * (values == peer)) * available[:, j : j + 1, :]
    return np.where(available & (counts >= minimum), result / np.maximum(counts, 1), np.nan)


def evidence(predictions, eligible, safe, symbols, minimum, tail):
    require(
        predictions.shape == (2, *eligible.shape) and eligible.shape == safe.shape == (*symbols.shape, 2),
        "交易资格错位",
    )
    require(0 < tail < 0.5 and not np.any(safe & ~eligible), "分位或安全标记有误")
    for scores in predictions:
        np.testing.assert_array_equal(eligible, np.isfinite(scores))
    simple, full = predictions
    percentile = same_side_rank(full, minimum)
    simple_rank = same_side_rank(simple, minimum)
    weak = (percentile <= tail) & (full < 0)
    repeat = np.zeros_like(weak)
    repeat[1:] = weak[:-1] & weak[1:] & (symbols[:-1] == symbols[1:])[:, :, None]
    return (
        np.zeros_like(weak),
        weak,
        percentile >= 1 - tail,
        (simple_rank <= tail) & (simple < 0),
        repeat,
        percentile <= tail,
        (percentile <= tail / 2) & (full < 0),
        weak,
        np.isfinite(percentile) & (full < 0),
        eligible & ~safe,
        weak,
    )


def pause_entry(selected, mask, method):
    require(
        selected.ndim == 2 and selected.shape[1] == 2 and len(mask) == len(selected) and 0 <= method <= 10,
        "选币信号无效",
    )
    hit = np.zeros_like(selected, dtype=bool)
    i, slot = np.nonzero(selected)
    item = selected[i, slot]
    hit[i, slot] = mask[i, abs(item) - 1, (item > 0).astype(int)]
    if method == 7:
        return hit.any(1)
    if method == 10:
        return hit.all(1)
    return ((selected != 0).sum(1) == 1) & hit.any(1)


def adjust(allowed, paused):
    require(
        allowed.ndim == 2 and paused.shape == (len(allowed),) and paused.dtype == np.bool_, "调仓许可形状错误"
    )
    result = allowed.copy()
    result[paused] = 0
    result.setflags(write=False)
    return result
