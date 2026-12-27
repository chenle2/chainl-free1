from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def arrange(scores, valid, interval, origin, bonus, ranks, persistence):
    n, m = scores.shape
    if m < 16 or interval < 1 or origin < 0 or origin >= n:
        raise ValueError("调仓区间无效或合约数量不足")
    weights = np.zeros_like(scores)
    prev = np.zeros(m, dtype=np.int8)
    score = np.zeros(m, dtype=np.float64)
    used = np.zeros(m, dtype=np.bool_)
    for i in range(origin, n, interval):
        if np.sum(valid[i]) < 16:
            prev[:] = 0
            continue
        used[:] = False
        for sign in (-1, 1):
            for j in range(m):
                x = sign * scores[i, j]
                if ranks:
                    better = 0
                    for k in range(m):
                        better += int(
                            valid[i, k]
                            and (
                                sign * scores[i, k] > x or (sign * scores[i, k] == x and sign * k > sign * j)
                            )
                        )
                    x = -float(better)
                if prev[j] == sign:
                    x += bonus
                elif persistence and i > origin and valid[i - interval, j]:
                    x = min(x, sign * scores[i - interval, j])
                score[j] = x
            for _ in range(4):
                best = -1
                strength = -np.inf
                for j in range(m):
                    if used[j] or not valid[i, j]:
                        continue
                    if score[j] > strength or (score[j] == strength and sign * j > sign * best):
                        best = j
                        strength = score[j]
                if best < 0:
                    raise ValueError("合约数量不足")
                used[best] = True
                weights[i, best] = sign * 0.125
        for j in range(m):
            prev[j] = int(np.sign(weights[i, j]))
    return weights


CONFIGS = {
    "标准": (0.0, False, False),
    "保留一位": (1.5, True, False),
    "保留两位": (2.5, True, False),
    "保留三位": (3.5, True, False),
    "两轮评分": (0.0, False, True),
    "偏移0.1": (0.1, False, False),
    "偏移0.25": (0.25, False, False),
}


def rating(panel, active, state):
    raw = state.entries[:, :, 3] - state.entries[:, :, 4]
    valid = active & np.isfinite(raw)
    if raw.shape != panel.close.shape:
        raise ValueError("多空比与合约时间轴不一致")
    count = np.sum(valid, axis=1, keepdims=True)
    mean = np.where(valid, raw, 0.0).sum(1, keepdims=True) / np.maximum(1, count)
    difference = np.where(valid, raw - mean, 0.0)
    sigma = np.sqrt(np.sum(difference * difference, axis=1, keepdims=True) / np.maximum(1, count))
    return difference / np.maximum(1.0e-9, sigma), valid
