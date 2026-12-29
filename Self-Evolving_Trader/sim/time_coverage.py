from __future__ import annotations

import numpy as np

from .feedback import require


def factors(target, estimates, days, spot, clock, size, mode, start, hours, minimum, liquid):
    require(0 < hours <= 24 and 0 <= start < 24 and 1 <= mode <= 8 and size >= 1, "交易窗口参数异常")
    require(target.shape == estimates.shape == days.shape == spot.shape, "交易矩阵错位")
    scale = np.ones_like(target, dtype=float)
    if mode != 8:
        scale[estimates > 0] = 0.0
    if mode == 1:
        return scale
    thin, sparse = days < minimum, spot < liquid
    if mode in (2, 7, 8):
        mask = thin & sparse
    elif mode == 3:
        mask = thin
    elif mode == 4:
        mask = sparse
    elif mode == 5:
        mask = ~(thin | sparse)
    else:
        mask = np.ones_like(thin)
    active = ((clock // 3600 - start) % 24)[:, None] < hours
    filter_short = active & (target < 0) & mask
    scale[filter_short] = np.minimum(scale[filter_short], 1 / size if mode == 7 else 0.0)
    return scale
