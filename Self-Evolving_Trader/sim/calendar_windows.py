from __future__ import annotations

import numpy as np

from .feedback import require


def full_months(clock, timezone_hours):
    require(
        clock.ndim == 1 and len(clock) > 0 and np.all(np.diff(clock) == 3600) and (clock % 3600 == 0).all(),
        "小时序列不连续",
    )
    local = clock + timezone_hours * 3600
    months = (local // 86400).astype("datetime64[D]").astype("datetime64[M]")
    labels, indices, counts = np.unique(months, return_index=True, return_counts=True)
    width = (
        np.diff(np.r_[labels, labels[-1] + np.timedelta64(1, "M")].astype("datetime64[D]")).astype(int) * 24
    )
    windows = []
    for month, start, count, expected in zip(labels, indices, counts, width, strict=True):
        if count != expected:
            continue
        require(local[start] % 86400 == 0 and count % 24 == 0, "日历月起点错误")
        windows.append((str(month), int(start), int(start + count)))
    return windows


def pieces(lengths, first, end):
    require(0 <= first < end <= sum(lengths) and all(n > 0 for n in lengths), "区间越界")
    cursor = 0
    for i, width in enumerate(lengths):
        a = max(first, cursor)
        b = min(end, cursor + width)
        if a < b:
            yield i, a - cursor, b - cursor
        cursor += width
