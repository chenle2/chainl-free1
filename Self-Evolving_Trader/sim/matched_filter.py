from __future__ import annotations

import numpy as np

from .feedback import require
from .risk_paths import Route


def pauses(route, scores, spec):
    require(scores.shape == (len(route.orders), 40, 8, 3), "评分表与原始决策不符")
    time, slot = np.nonzero(route.orders)
    target = route.orders[time, slot]
    col = np.abs(target) - 1
    side = target > 0
    index = col * 2 + side.astype(int)
    prediction = scores[time, index]
    x = prediction[:, :, 1]
    eligible = (route.permitted[time, col] > 0) & np.isfinite(x).all(1)

    def against(a, b):
        return (b < 0) & (a - b >= spec["阈值"])

    def merged(condition):
        raw = np.zeros(len(route.orders), bool)
        raw[time[eligible & condition]] = True
        return raw

    change = against(x[:, 2], x[:, 3])
    net = against(x[:, 0], x[:, 1])
    opposite = against(x[:, 3], x[:, 2])
    across = against(prediction[:, 2, :], prediction[:, 3, :])
    tests = [
        np.zeros(len(x), bool),
        change,
        x[:, 2] < -spec["阈值"],
        x[:, 3] < -spec["阈值"],
        opposite,
        net,
        x[:, 1] < -spec["阈值"],
        across.sum(1) >= 2,
        (x[:, 5] < spec["盈利率"]) & (x[:, 5] < x[:, 4]),
        against(x[:, 6], x[:, 7]),
        change,
        change,
        x[:, 0] < -spec["阈值"],
        change & net,
        across[:, 0],
        across[:, 2],
    ]
    patterns = np.stack([merged(v) for v in tests])
    for k in range(1, len(patterns[10])):
        if patterns[10, k - 1]:
            patterns[10, k] = False
    patterns[11, 1:] &= patterns[1, :-1]
    patterns[11, 0] = False
    require(len(spec["条件"]) == len(patterns) and not patterns[0].any(), "触发条件数变化")
    return patterns


def filtered(route, flags):
    require(flags.shape == (len(route.orders),) and flags.dtype == np.bool_, "预警时刻错误")
    choices = route.permitted.copy()
    choices[flags] = 0
    require(not choices[flags].any(), "暂停时点仍允许开仓")
    return Route(route.orders, choices, route.calendar, route.active)


def affected(before, after, flags, first):
    old = before[before[:, 6] == 0, 0].astype(np.int64)
    new = after[after[:, 6] == 0, 0].astype(np.int64)
    idx = (old - first) // 3600
    current = (new - first) // 3600
    require(not flags[current].any() and np.all(idx >= 0) and np.all(current >= 0), "预警后误开仓")
    return [
        int(flags.sum()),
        len(old),
        len(new),
        len(np.unique(idx[flags[idx]])),
        len(np.setdiff1d(old, new)),
        len(np.setdiff1d(new, old)),
    ]
