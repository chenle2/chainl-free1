from __future__ import annotations

import numpy as np

from .feedback import require

DAY = 86400


def available_days(clock, observations, days, lag):
    data = np.asarray(observations, dtype=np.int64)
    require(days > 0 and lag >= 1 and np.all(np.diff(data) > 0) and np.all(data % DAY == 0), "日线时间错误")
    stop = clock // DAY * DAY - lag * DAY
    return np.searchsorted(data, stop) - np.searchsorted(data, stop - days * DAY)


def spot_coverage(traded, spans, hours):
    active = np.zeros_like(traded, dtype=np.int64)
    for left, right in spans:
        if right - left < hours:
            continue
        history = np.lib.stride_tricks.sliding_window_view(traded[left:right], hours, axis=0)
        active[left + hours - 1 : right] = history.sum(axis=-1)
    return active


def adjust(target, estimates, days, spot, clock, size, mode, minimum, spot_minimum):
    require(size >= 1 and 1 <= mode <= 10, "仓位调整方式不合法")
    require(target.shape == estimates.shape == days.shape == spot.shape, "跨市场资料未对齐")
    limited = np.ones_like(target, dtype=float)
    short = target < 0
    if mode in (2, 8):
        limited[short & (days < minimum)] = 1 / size
    elif mode in (3, 9):
        limited[short & (days < minimum)] = 0.0
    elif mode == 4:
        limited[short & (days == 0)] = 1 / size
    elif mode == 5:
        limited[short & (spot < spot_minimum)] = 1 / size
    elif mode == 6:
        limited[short & (days >= minimum)] = 1 / size
    elif mode == 7:
        limited[short & ((clock[:, None] % DAY) < 8 * 3600)] = 0
    elif mode == 10:
        limited.fill(1 / size)
    if mode not in (8, 9):
        limited[estimates > 0] = 0
    return limited
