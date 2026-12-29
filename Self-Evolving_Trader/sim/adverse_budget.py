from __future__ import annotations

import numpy as np

from .feedback import require


def adverse_range(bars, length):
    require(
        bars.ndim == 4 and bars.shape[1] == 60 and bars.shape[3] >= 4 and 1 <= length <= 60,
        "标记价格形状异常",
    )
    flat = bars.reshape(-1, bars.shape[2], bars.shape[3])
    left = flat[: len(flat) - length + 1, :, 0]
    high = flat[length - 1 :, :, 1]
    low = flat[length - 1 :, :, 2]
    valid = (left > 0) & (low > 0) & (high >= low) & np.isfinite(left) & np.isfinite(high)
    prior = np.where(valid, left, 1.0)
    adverse = np.zeros((len(flat), flat.shape[1], 2))
    adverse[length - 1 :, :, 0] = np.where(valid, np.maximum(high / prior - 1.0, 0.0), np.nan)
    adverse[length - 1 :, :, 1] = np.where(valid, np.maximum(1.0 - low / prior, 0.0), np.nan)
    return adverse.reshape(len(bars), 60, -1, 2).max(axis=1)


def trailing_risk(bars, spans, length, quantile):
    score = np.full((3, len(bars), bars.shape[2], 2), np.nan)
    price = np.full(score.shape[1:3], np.nan)
    for start, end in spans:
        if end <= start:
            continue
        shock = adverse_range(bars[start:end], length)
        price[start + 1 : end] = bars[start : end - 1, -1, :, 3]
        for idx, n in enumerate((24, 72)):
            if end - start <= n:
                continue
            history = np.lib.stride_tricks.sliding_window_view(shock[:-1], n, axis=0)
            score[idx, start + n : end] = history.max(axis=-1)
            if not idx:
                score[2, start + n : end] = np.quantile(history, quantile, axis=-1)
    return price, score


def reserve(rank, original, selected, prices, scores, tick, size, mode, cfg):
    require(
        3 <= mode <= 9 and size >= 1.0 and np.isclose(cfg[5], 0.06) and np.isclose(cfg[7], 0.8),
        "下单预算异常",
    )
    require(rank.shape == original.shape == prices.shape == selected.shape == tick.shape, "预算维度不符")
    require(np.all((original >= 0) & (original <= 1)), "无效原仓位")
    subset = scores[{4: 1, 5: 2}.get(mode, 0)]
    against = rank < 0
    if mode == 6:
        against = ~against
    shock = np.where(against, subset[:, :, 0], subset[:, :, 1])
    ready = np.isfinite(prices) & (prices > 0) & np.isfinite(shock) & (tick > 0)
    spread = np.maximum(0.0002, tick / (2 * np.where(ready, prices, 1)))
    cost = 2 * ((cfg[3] + cfg[4]) / 1e4 + spread)
    minimum = cfg[5] + np.where(ready, shock, 0.0) + cost
    allocation = cfg[7] / minimum
    if mode == 7:
        count = np.maximum(1, np.count_nonzero((selected != 0) & (original > 0), axis=1, keepdims=True))
        allocation /= count
    nominal = abs(rank) * cfg[1] * 0.98
    maximum = np.where(ready, allocation / np.maximum(nominal, 1e-10), 1.0)
    if mode == 9:
        maximum = np.maximum(1, maximum)
    answer = np.minimum(original, maximum / size)
    require(np.isfinite(answer).all() and (answer <= original).all(), "预算变更不能增加目标")
    return answer, shock, ready
