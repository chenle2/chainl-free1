from __future__ import annotations

import numpy as np

from .feedback import require


def proposes(rank, wanted, floor, spans, threshold, unit):
    require(rank.shape == wanted.shape and floor.shape == (len(spans), rank.shape[1]), "维度不一致")
    amount = abs(rank)
    eligible = (wanted == 0) & (amount >= threshold)
    for i, (a, b) in enumerate(spans):
        eligible[a:b] &= amount[a:b] * unit < floor[i]
    return np.where(eligible, np.sign(rank) * (0.23 + 0.015 * amount), 0.0)


def tenure(wanted, promoted, spans):
    require(
        wanted.shape == promoted.shape and not np.any((wanted != 0) & (promoted != 0)), "原始与延续目标冲突"
    )
    kept = np.where(wanted != 0, wanted, promoted)
    same = np.zeros_like(wanted, dtype=bool)
    same[1:] = kept[1:] * kept[:-1] > 0
    for a, b in spans:
        if a < b:
            same[a] = False
    loc = np.arange(len(kept))[:, None]
    last = np.maximum.accumulate(np.where(wanted != 0, loc, -1), axis=0)
    reset = np.maximum.accumulate(np.where(same, -1, loc), axis=0)
    return np.where((last >= reset) & (promoted != 0), loc - last, 0)


def keep(rank, scale, selected, enhanced, ages, horizon, queue):
    require(
        horizon > 0
        and rank.shape == scale.shape == selected.shape == enhanced.shape == ages.shape == queue.shape,
        "持有参数错误",
    )
    slots = 2 - np.count_nonzero(selected, axis=1, keepdims=True)
    require((slots >= 0).all(), "已有目标数量超过两笔")
    valid = (enhanced != 0) & (ages > 0) & (ages <= horizon)
    sorted_flags = np.take_along_axis(valid, queue, axis=1)
    used = sorted_flags & (sorted_flags.cumsum(axis=1) <= slots)
    retained = np.zeros_like(valid)
    np.put_along_axis(retained, queue, used, axis=1)
    require(
        not np.any(retained & (selected != 0)) and not np.any(retained & (enhanced * rank <= 0)),
        "延续目标有误",
    )
    revised = np.where(retained, enhanced, rank)
    blocked = retained.any(axis=1, keepdims=True) & (selected == 0) & ~retained
    revised[blocked] = 0.0
    return revised, np.where(retained, 0.0, scale), retained
