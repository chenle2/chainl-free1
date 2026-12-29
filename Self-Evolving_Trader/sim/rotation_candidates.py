from __future__ import annotations

from hashlib import sha256

import numpy as np

from .feedback import require


def ranked_slots(weights, names, spans, targets):
    require(weights.ndim == 2 and weights.shape == names.shape == targets.shape, "信号矩阵无法对应")
    require(
        (np.isfinite(weights) & np.isfinite(targets)).all()
        and (np.count_nonzero(targets, axis=1) <= 2).all(),
        "入场信号不完整",
    )
    result = np.zeros((len(weights), 2), dtype=np.int64)
    for a, b in spans:
        require((names[a:b] == names[a]).all(), "时段中途替换了交易对")
        base = np.argsort(names[a], kind="stable")
        values = np.round(abs(weights[a:b, base]), 10)
        rank = base[np.argsort(-values, kind="stable", axis=1)]
        proposed = np.take_along_axis(targets[a:b], rank, axis=1)
        active = proposed != 0
        t, j = np.nonzero(active)
        slot = active.cumsum(1)[t, j] - 1
        columns = rank[t, j]
        signs = np.sign(proposed[t, j]).astype(int)
        require(np.array_equal(signs, np.sign(weights[a + t, columns])), "目标与权重方向不一致")
        result[a + t, slot] = signs * (columns + 1)
    np.testing.assert_array_equal((result != 0).sum(1), (targets != 0).sum(1))
    return result


def unique_schedules(candidates):
    require(candidates.ndim >= 3 and candidates.dtype.kind in "iu", "订单轨迹无效")
    hashes = {}
    representatives = []
    for i, targets in enumerate(candidates):
        value = sha256(np.ascontiguousarray(targets).tobytes()).hexdigest()
        first = hashes.setdefault(value, i)
        require(np.array_equal(candidates[first], targets), "订单轨迹摘要不一致")
        representatives.append(first)
    return np.asarray(representatives, dtype=np.int64)
