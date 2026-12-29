from __future__ import annotations

import numpy as np

from .feedback import require


def screen(weight, selected, score, clock, counts, spot, size, rule, period, known, liquid):
    require(weight.shape == selected.shape == score.shape == counts.shape == spot.shape, "筛选资料维度不一致")
    require(1 <= rule <= 11 and 0 < period <= 24 and size >= 1, "持仓条件无效")
    hour = (clock[:, None] // 3600) % 24
    offset = {10: 8, 11: 16}.get(rule, 0)
    window = (hour - offset) % 24 < period
    unlisted = (weight < 0) & (counts < known) & (spot < liquid)
    extra = {3: 3, 4: 6}.get(rule, 0)
    avoid = unlisted & ((hour - offset + extra) % 24 < period + extra)
    if rule == 7:
        avoid = unlisted
    amount = np.ones_like(weight, dtype=float)
    if rule != 9:
        amount[score > 0] = 0.0
    amount[avoid] = np.minimum(amount[avoid], 1 / size if rule == 8 else 0.0)
    revised = weight
    if rule in (2, 5, 6, 9, 10, 11):
        close = unlisted & window
        if rule == 5:
            close &= hour == 0
        if rule != 6:
            close |= close.any(axis=1, keepdims=True) & (selected == 0)
        revised = np.where(close, 0.0, weight)
    return revised, amount
