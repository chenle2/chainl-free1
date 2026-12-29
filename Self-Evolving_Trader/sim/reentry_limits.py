from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .feedback import require


@dataclass(frozen=True)
class ClosedTrades:
    age: np.ndarray
    direction: np.ndarray
    reason: np.ndarray
    consecutive: np.ndarray


def closing_history(clock, spans, events, columns, delay):
    require(len(clock) > 0 and 0 <= delay < 60 and np.all(np.diff(clock) == 3600), "时点未对齐")
    require(np.all(np.diff(events[:, 0]) >= 0), "参考成交时点倒序")
    shape = len(clock), columns
    age = np.full(shape, np.inf)
    direction = np.zeros(shape, dtype=np.int8)
    reason = np.zeros_like(direction)
    consecutive = np.zeros(shape, dtype=bool)
    settled = events[(events[:, 2] != 0) & (abs(events[:, 3] + events[:, 14]) < 1e-8)]
    for first, last in spans:
        if last == first:
            continue
        start = clock[first]
        stop = clock[last - 1] + 3600
        ticks = clock[first:last] + delay * 60
        rows = settled[(settled[:, 0] >= start) & (settled[:, 0] < stop)]
        for j in range(columns):
            fills = rows[rows[:, 1] == j]
            if not len(fills):
                continue
            visible = np.searchsorted(fills[:, 0] + 60, ticks, side="right") - 1
            index = np.flatnonzero(visible >= 0)
            pos = visible[index]
            lookup = (first + index, j)
            age[lookup] = ticks[index] - fills[pos, 0]
            direction[lookup] = -np.sign(fills[pos, 3])
            reason[lookup] = fills[pos, 2]
            prev = fills[np.maximum(pos - 1, 0)]
            consecutive[lookup] = (
                (pos >= 1) & (prev[:, 2] == 2) & (fills[pos, 2] == 2) & (prev[:, 3] * fills[pos, 3] > 0)
            )
    return ClosedTrades(age, direction, reason, consecutive)


def adjust(history, rank, allowed, size, horizon, mode):
    require(horizon > 0 and size >= 1 and mode in range(1, 6), "再入场参数无效")
    require(rank.shape == allowed.shape == history.age.shape, "信号和状态维度不同")
    aligned = history.direction * rank
    mask = (history.age < 3600 * horizon) & (history.reason == (1 if mode == 4 else 2))
    mask &= (aligned < 0) if mode == 5 else (aligned > 0)
    if mode == 3:
        mask &= history.consecutive
    maximum = 0.0 if mode == 2 else 1.0 / size
    different = mask & (allowed > maximum)
    scale = np.where(different, maximum, allowed)
    require(
        np.isfinite(scale).all() and (scale >= 0).all() and (scale <= allowed).all(), "缩量后开仓额度增加"
    )
    return scale, different
