from __future__ import annotations

import numpy as np

from .feedback import require


def original_mask(selected, width):
    index = np.arange(1, width + 1)[None, :, None] * np.array([-1, 1])[None, None, :]
    return (selected[:, 0, None, None] == index) | (selected[:, 1, None, None] == index)


def preference(mode, original, weight, valid, safe, scores):
    require(
        scores.shape == (2, *valid.shape) and valid.shape == safe.shape == (*weight.shape, 2), "预测维度不符"
    )
    require(1 <= mode <= 8, "未知筛选条件")
    names = original_mask(original, weight.shape[1])
    if mode in (1, 8):
        permitted = names if mode == 1 else names & safe
        return np.where(permitted, abs(weight)[:, :, None], -np.inf)
    allowed = valid.copy()
    if mode == 4:
        allowed &= safe
    elif mode == 5:
        allowed &= weight[:, :, None] * np.array([-1, 1])[None, None, :] > 0
    elif mode == 7:
        allowed &= names
    score = scores[0 if mode == 2 else 1]
    return np.where(allowed & np.isfinite(score), score, -np.inf)


def choose_one(clock, score, legal, mode, phase, spacing, holding, offset):
    require(
        score.shape == legal.shape
        and len(clock) == len(score)
        and 0 <= phase < spacing
        and 0 < holding < spacing,
        "决策间隔异常",
    )
    require(np.all(np.diff(clock) == 3600) and 24 % spacing == 0 and score.shape[2] == 2, "时间或方向异常")
    tick = (clock + offset) // 3600
    active = (tick % spacing) == phase
    winner = score.reshape(len(clock), -1).argmax(axis=1)
    col, side = winner // 2, winner % 2
    best = score[np.arange(len(clock)), col, side]
    accepted = active & (best > 0)
    if mode == 6:
        side = 1 - side
        accepted &= legal[np.arange(len(clock)), col, side]
    index = np.flatnonzero(accepted)
    sign = (col[index] + 1) * (side[index] * 2 - 1)
    decision = np.zeros((len(score), 2), dtype=np.int64)
    valid = np.zeros(score.shape[:2], dtype=np.float64)
    valid[index, col[index]] = 1
    for lag in range(holding):
        ok = index + lag < len(tick)
        ids = index[ok]
        same_day = tick[ids] // 24 == tick[ids + lag] // 24
        decision[ids[same_day] + lag, 0] = sign[ok][same_day]
    require(not np.any(valid[~active]) and (valid.sum(1) <= 1).all(), "出现重复开仓时点")
    return decision, valid
