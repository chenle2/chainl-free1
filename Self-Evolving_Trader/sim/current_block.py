from __future__ import annotations

import numpy as np

from .feedback import require
from .individual_routing import flags


def append_rates(stamps, names, events):
    require(
        len(set(names)) == len(names) and np.all(np.diff(stamps) == 3600) and not stamps[0] % 3600,
        "小时轴或合约无效",
    )
    values = np.zeros((len(stamps), len(names)))
    seen = set()
    keys = {v: i for i, v in enumerate(names)}
    for name, ms, rate, mark in events:
        if ms < stamps[0] * 1000:
            continue
        require(ms < (stamps[-1] + 3600) * 1000 and name in keys, "资金费不在窗口内")
        require(
            np.isfinite(rate) and mark > 0 and np.isfinite(mark) and 0 <= ms % 3600000 <= 5000,
            "资金费用的价格或时点异常",
        )
        slot = (ms // 3600000 - stamps[0] // 3600, keys[name])
        require(slot not in seen, "同一资金时点重复")
        seen.add(slot)
        values[slot] = rate * mark
    return values


def aggregate(stamps, names, trades, marks, events, limits):
    n = len(stamps)
    size = len(names)
    require(trades.shape == (n * 60, size, 8) and marks.shape == (n * 60, size, 4), "分钟与小时对齐失败")
    require(
        all(name in limits for name in names) and np.isfinite(trades).all() and np.isfinite(marks).all(),
        "市场记录缺失",
    )
    ticks = trades.reshape(n, 60, size, 8)
    tape = np.ascontiguousarray(ticks[:, :, :, 3:8])
    tagged = np.ascontiguousarray(marks.reshape(n, 60, size, 4))
    units = np.array([[float(limits[name][k]) for name in names] for k in ("step", "minimum", "notional")])
    require((units > 0).all(), "交易数量限制缺失")
    market = np.zeros((n, size, 7))
    market[:, :, 0] = ticks[:, 0, :, 0]
    market[:, :, 1] = ticks[:, -1, :, 3]
    market[:, :, 2] = append_rates(stamps, names, events)
    market[:, :, 3] = tape[:, :, :, 3:5].sum((1, 3))
    market[:, :, 4] = np.array([float(limits[n]["tick"]) for n in names])
    market[:, :, 5] = 1
    market[:, :, 6] = market[:, :, 1]
    return tape, tagged, units, market


def historical_gate(past, extension, known, good, periods, embargo):
    require(
        past.ndim == extension.ndim == known.ndim == good.ndim == 1
        and len(past) == len(known)
        and len(extension) == len(good),
        "候选收益缺口",
    )
    options = {"准备天数": len(past), "隔离": embargo, "回看": periods}
    merged = np.r_[past, extension]
    usable = np.r_[known, good]
    gate = flags(merged[None, :], usable[None, :], options)[0]
    for n in range(1, len(extension) + 1):
        end = len(past) + n
        check = flags(merged[None, :end], usable[None, :end], options)
        np.testing.assert_array_equal(check[0], gate[:n])
    return gate
