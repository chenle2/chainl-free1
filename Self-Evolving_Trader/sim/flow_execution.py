from __future__ import annotations

import numpy as np

from .feedback import require
from .monthly_entry import ratio


def trade_costs(config, variant):
    require(variant in (0, 1, 2, 3) and config.shape == (15,), "费用情形未知")
    updated = config.copy()
    if variant & 1:
        updated[10] = 0.0
    if variant & 2:
        updated[11] = 0.0
    return updated


def directional_price(tape, side, tick, slip):
    require(
        tape.shape == (len(side), 5) and (abs(side) == 1).all() and (tick > 0).all(), "成交方向或价格单位无效"
    )
    rows = np.arange(len(side))
    idx = (side > 0).astype(int)
    mid = ratio(tape[rows, 3 + idx], tape[rows, 1 + idx])
    projected = mid + side * (mid * slip + np.maximum(mid * 0.0002, tick / 2))
    return mid, projected


def excursion(clock, ranges, prices, market, signals, permit, config, minute, periods, offset):
    require(
        0 < minute < config[8] and np.all((permit > 0).sum(1) <= 20) and not signals[:, 1].any(),
        "入场参数有误",
    )
    scheduled = (signals[:, 0] != 0) & (permit > 0).any(1)
    hours = np.flatnonzero(scheduled)
    indices = signals[hours, 0]
    direction = np.sign(indices)
    column = abs(indices) - 1
    check = int(config[8])
    now = prices[hours, minute - 1, column, 0]
    previous = prices[hours, check - 1, column, 0]
    quote = prices[hours, check, column]
    mid, entry = directional_price(quote, direction, market[hours, column, 4], config[11])
    limits = np.empty(len(clock), dtype=np.int64)
    for left, right in ranges:
        limits[left:right] = right
    stats = np.column_stack(
        [
            clock[hours],
            column,
            direction,
            now,
            previous,
            mid,
            entry,
            direction * (ratio(previous, now) - 1) * 10000,
            direction * (ratio(mid, previous) - 1) * 10000,
            abs(ratio(entry, mid) - 1) * 10000,
        ]
    )
    values = np.full((len(hours), len(periods), 5), np.nan)
    for j, length in enumerate(periods):
        ending = hours + length
        valid = ending < limits[hours]
        h = ending[valid]
        c = column[valid]
        side = direction[valid]
        _, sell = directional_price(prices[h, check, c], -side, market[h, c, 4], config[11])
        last = prices[h, check - 1, c, 0]
        gross = side * (sell - entry[valid])
        cost = config[10] * (entry[valid] + sell)
        same = (clock[h] + offset) // 86400 == (clock[hours[valid]] + offset) // 86400
        values[valid, j] = np.column_stack(
            [
                same,
                side * (ratio(last, previous[valid]) - 1) * 10000,
                side * (ratio(last, now[valid]) - 1) * 10000,
                ratio(gross, entry[valid]) * 10000,
                ratio(gross - cost, entry[valid]) * 10000,
            ]
        )
    return stats, values
