from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def subset(allocations, scores, length, reserve, penalty):
    cases, count, coins = allocations.shape
    selection = np.zeros((cases, length), dtype=np.int32)
    protected = np.zeros(count, dtype=np.float64)
    accepted = np.zeros(count, dtype=np.bool_)
    strength = np.zeros(count)
    dependency = np.zeros(count)
    shared = np.zeros(cases)
    replacements = np.zeros(cases)
    for i in range(cases):
        for k in range(count):
            strength[k] = scores[i, k] + protected[k]
            accepted[k] = False
            dependency[k] = 0.0
        for rank in range(length):
            highest = -np.inf
            found = -1
            for k in range(count):
                if accepted[k]:
                    continue
                value = strength[k] - penalty * dependency[k]
                if value > highest:
                    highest = value
                    found = k
            selection[i, rank] = found
            accepted[found] = True
            if i > 0:
                same = False
                for j in range(length):
                    if selection[i - 1, j] == found:
                        same = True
                replacements[i] += int(not same)
            for k in range(count):
                if k == found:
                    continue
                overlap = 0.0
                for j in range(coins):
                    a = allocations[i, k, j]
                    b = allocations[i, found, j]
                    if a * b > 0:
                        overlap += min(abs(a), abs(b))
                if accepted[k]:
                    shared[i] += overlap
                else:
                    dependency[k] = max(dependency[k], overlap)
        for k in range(count):
            protected[k] = reserve if accepted[k] else 0.0
    return selection, shared / (length * (length - 1) / 2), replacements


def select_five(allocations, scores, reserve, penalty):
    weights = np.asarray(allocations, dtype=float)
    expected = np.asarray(scores, dtype=float)
    if weights.ndim != 3 or expected.shape != weights.shape[:2] or len(weights) == 0 or weights.shape[1] < 5:
        raise ValueError("策略评分与目标仓位没有对齐")
    if (
        not np.isfinite(expected).all()
        or not np.isfinite(weights).all()
        or np.max(abs(weights).sum(axis=2)) > 1.00001
    ):
        raise ValueError("组合权重或历史得分有误")
    if min(reserve, penalty) < 0 or not np.isfinite((reserve, penalty)).all():
        raise ValueError("组合惩罚系数必须非负且有限")
    return subset(weights, expected, 5, reserve, penalty)


def aggregate(orders, selected, ceiling, redistribute):
    if not 0.0 < ceiling <= 1.0 or selected.shape != (len(orders), 5):
        raise ValueError("选择数量或仓位上限有误")
    book = orders[np.arange(len(orders))[:, None], selected].mean(axis=1)
    capped = np.clip(book, -ceiling, ceiling)
    if redistribute:
        for side in (1.0, -1.0):
            active = book * side > 1.0e-8
            original = np.maximum(0.0, side * book)
            size = (original * active).sum(1, keepdims=True)
            current = abs(capped) * active
            spare = np.maximum(0.0, ceiling - current) * active
            free = spare.sum(1, keepdims=True)
            gap = np.maximum(size - current.sum(1, keepdims=True), 0.0)
            capped += side * spare * np.minimum(1.0, gap / np.maximum(1.0e-8, free))
    if np.max(abs(capped).sum(1)) > 1.00001 or np.max(abs(capped)) > ceiling + 1.0e-8:
        raise ValueError("分散仓位后超过原风险限额")
    return capped
