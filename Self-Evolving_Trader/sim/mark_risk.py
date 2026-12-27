from __future__ import annotations

import numpy as np

from .basket import utc


def minute_path(folder, frame, first, end):
    if first % 86400 or end % 86400 or end <= first:
        raise ValueError("标记价格时间范围错误")
    points = []
    for day in range(first, end, 86400):
        bars = []
        for symbol in frame.symbols:
            path = folder / f"{utc(day)[:10]}-{symbol}-markPriceKlines.npz"
            with np.load(path, allow_pickle=False) as raw:
                ticks = raw["bars"]
            if not np.array_equal(ticks[:, 0], np.arange(day, day + 86400, 60)):
                raise ValueError("分钟标记价格缺失")
            if not np.all((ticks[:, 2] >= ticks[:, 4]) & (ticks[:, 4] >= ticks[:, 3]) & (ticks[:, 3] > 0)):
                raise ValueError("标记价格无效")
            bars.append(ticks[:, 2:5])
        points.append(np.stack(bars, axis=1))
    return np.concatenate(points)


def mark_path(log, grid, first, marks, maintenance):
    times = np.arange(len(marks)) * 60 + first
    indices = grid.searchsorted(times, side="right") - 1
    if indices[0] < 0 or times[-1] >= grid[-1] + 3600:
        raise ValueError("持仓时间范围未覆盖标记价格")
    cash = log[indices, 0]
    qty = log[indices, 2:]
    adverse = np.where(qty < 0, marks[:, :, 0], marks[:, :, 1])
    close = marks[:, :, 2]
    nav = cash + np.sum(qty * close, axis=1)
    bound = cash + np.sum(qty * adverse, axis=1)
    distance = nav - np.sum(abs(qty) * close, axis=1) * maintenance
    return times, nav, bound, distance


def upper_at_adverse_price(log, grid, first, marks):
    times = np.arange(len(marks)) * 60 + first
    indices = grid.searchsorted(times, side="right") - 1
    if indices[0] < 0 or times[-1] >= grid[-1] + 3600:
        raise ValueError("持仓时间范围未覆盖标记价格")
    qty = log[indices, 2:]
    favorable = np.where(qty < 0, marks[:, :, 1], marks[:, :, 0])
    maximum = log[indices, 0] + np.sum(qty * favorable, axis=1)
    swing = np.max(abs(qty) * (marks[:, :, 0] - marks[:, :, 1]), axis=1)
    return maximum - swing
