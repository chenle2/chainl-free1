from __future__ import annotations

import numpy as np

from .feedback import require


def measurements(prices, symbols, anchors, minimum):
    require(
        prices.shape == symbols.shape and prices.ndim == 2 and 0 < minimum <= prices.shape[1], "市场宽度有误"
    )
    require(
        np.all(np.diff(anchors) == 24) and np.all((anchors >= 0) & (anchors < len(prices))), "交易日排列有误"
    )
    values = np.full((len(anchors), 3), np.nan)
    for i, t in enumerate(anchors):
        if t < 26:
            continue
        slab = prices[t - 26 : t - 1]
        names = symbols[t - 26 : t - 1]
        keep = np.all(names == names[0], axis=0) & np.all((slab > 0) & np.isfinite(slab), axis=0)
        if keep.sum() < minimum:
            continue
        increments = np.diff(np.log(slab[:, keep]), axis=0)
        market = np.median(increments, axis=1, keepdims=True)
        relative = np.sqrt(np.mean((increments - market) ** 2, axis=0))
        raw = np.sqrt(np.mean(increments**2, axis=0))
        values[i] = (np.sqrt(np.mean(market**2)), np.median(relative), np.median(raw))
    return values


def percentiles(values, length, minimum):
    require(0 < minimum <= length and values.ndim == 2 and values.shape[1] == 3, "滚动统计参数不正确")
    scores = np.full_like(values, np.nan, dtype=float)
    valid = np.isfinite(values).all(axis=1)
    for i in np.flatnonzero(valid):
        a = max(0, i - length)
        past = values[a:i][valid[a:i]]
        if len(past) < minimum:
            continue
        scores[i] = ((past < values[i]).sum(axis=0) + 0.5 * (past == values[i]).sum(axis=0)) / len(past)
    return scores


def schedules(scores, multipliers):
    require(tuple(multipliers) == (1, 2, 3, 5), "倍数设置变化")
    require(scores.ndim == 2 and scores.shape[1] == 3, "市场指标数量错误")
    market, dispersion, total = scores.T
    valid = np.isfinite(scores).all(axis=1)
    require(np.all((scores[valid] >= 0) & (scores[valid] <= 1)), "历史分位异常")
    base = np.where(
        valid & ((dispersion < 1 / 3) | (market > 2 / 3)),
        1,
        np.where(valid & (dispersion > 2 / 3) & (market <= 0.5), 3, 2),
    )
    spread = np.where(valid & (dispersion < 1 / 3), 1, np.where(valid & (dispersion > 2 / 3), 3, 2))
    risk = np.where(valid & (total < 1 / 3), 1, np.where(valid & (total > 2 / 3), 3, 2))
    shared = [np.full(len(scores), v, dtype=np.int64) for v in multipliers]
    paths = [*shared, base, 4 - base, spread, 4 - risk, risk]
    fixed = shared[2]
    collateral = np.choose(base - 1, [2, 3, 5])
    return np.stack(
        [np.stack([v, v], axis=-1) for v in paths]
        + [np.stack([fixed, base], axis=-1), np.stack([collateral, shared[1]], axis=-1)]
    )
