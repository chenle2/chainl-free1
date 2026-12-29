from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .feedback import require
from .monthly_entry import shift, trailing


@dataclass(frozen=True)
class Strength:
    ready: np.ndarray
    candidates: np.ndarray
    daily: np.ndarray
    recent: np.ndarray
    trend: np.ndarray


def prior_movement(close, weights, tradable, blocked, threshold, period):
    require(close.shape == weights.shape == tradable.shape == blocked.shape, "信号宽度不一致")
    price = shift(np.log(np.where(close > 0, close, np.nan)), 1)
    move = price - shift(price, 1)
    day = np.sqrt(trailing(move * move, 24) / 24)
    recent = np.sqrt(trailing(move * move, 6) / 6)
    trend = (price - shift(price, 6)) * np.sign(weights)
    ready = np.arange(len(price)) >= 25
    good = (
        (abs(weights) >= threshold)
        & tradable
        & np.isfinite(weights)
        & (day > 0)
        & np.isfinite(day)
        & ready[:, None]
    )
    good &= (weights >= 0) | ~blocked
    for lag in range(1, period):
        good &= np.sign(weights) * shift(weights, lag) >= threshold
    return Strength(ready, good, day, recent, trend)


def choose(original, weights, signal, mode):
    require(0 <= mode <= 7 and len(original) == len(weights) and original.shape[1] == 2, "候选方法无效")
    if mode == 0:
        return original.copy()
    magnitude = abs(weights)
    score = magnitude.copy()
    if mode in (2, 3):
        score *= signal.daily
    elif mode == 4:
        score *= signal.recent
    elif mode == 5:
        score /= np.maximum(signal.daily, 1e-9)
    elif mode == 7:
        score *= signal.trend
    score = np.where(signal.candidates & np.isfinite(score) & (score > 0), score, 0)
    output = original.copy()
    if mode in (3, 6, 7):
        output[signal.ready] = 0
    for i in range(1 if mode in (3, 7) else 2):
        free = (output[:, i] == 0) & signal.ready
        for j in range(2):
            held = output[:, j] != 0
            score[np.flatnonzero(held), abs(output[held, j]) - 1] = 0
        best = score.argmax(axis=1)
        ids = np.flatnonzero(free & (score.max(1) > 0))
        column = best[ids]
        output[ids, i] = (column + 1) * np.sign(weights[ids, column]).astype(int)
    require(not np.any((output[:, 0] != 0) & (abs(output[:, 0]) == abs(output[:, 1]))), "同一交易目标重复")
    if mode in (1, 2, 4, 5):
        require(np.array_equal(output[original != 0], original[original != 0]), "可用目标被递补项覆盖")
    return output
