from __future__ import annotations

import numpy as np

from .feedback import require


def valid_price(values):
    require(values.shape[-1] == 4, "标记字段错误")
    low, high = values[..., 2], values[..., 1]
    return (
        np.isfinite(values).all(-1)
        & (low > 0)
        & (low <= values[..., 3])
        & (values[..., 3] <= high)
        & (low <= values[..., 0])
        & (values[..., 0] <= high)
    )


def missing_runs(stamps, mask):
    require(
        stamps.ndim == mask.ndim == 1 and len(stamps) == len(mask) and np.all(np.diff(stamps) == 60),
        "时间格缺口",
    )
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8))).reshape(-1, 2)
    return [(int(stamps[i]), int(stamps[j - 1]), int(j - i)) for i, j in boundaries]


def reconcile(stamps, archived, trades, marks, other):
    require(archived.shape == (len(stamps), 4) and len(trades) == len(stamps), "归档对应错误")
    valid = valid_price(archived)
    labels = []
    for series in (marks, other):
        times = [int(row[0]) for row in series]
        require(
            len(times) == len(set(times)) and times == sorted(times) and all(t % 60000 == 0 for t in times),
            "独立分钟时点异常",
        )
        require(all(int(row[6]) == int(row[0]) + 59999 for row in series), "独立收盘时点异常")
        labels.append({int(row[0]) // 1000: row for row in series})
    result = []
    for i, t in enumerate(stamps):
        a = labels[0].get(t)
        b = labels[1].get(t)
        match = None
        if a and valid[i]:
            match = bool(np.allclose(np.asarray(a[1:5], dtype=float), archived[i], atol=1e-10, rtol=0))
        same = None if not b else bool(abs(float(b[4]) - trades[i]) < 1e-10)
        usable = bool(a and valid_price(np.asarray(a[1:5], dtype=float)))
        result.append([int(t), int(valid[i]), int(bool(a)), int(usable), match, int(bool(b)), same])
    return result
