from __future__ import annotations

import numpy as np

from .feedback import require
from .risk_paths import Route, extend_route


def supplemental(primary, orders, allow, mode):
    require(
        mode in range(5) and primary.orders.shape == orders.shape and primary.permitted.shape == allow.shape,
        "补充账户形状不符",
    )
    if mode == 0:
        return primary
    if mode in (1, 2):
        return extend_route(primary, orders, allow, mode)
    if mode == 3:
        forecast = extend_route(primary, orders, allow, 2)
        schedule = forecast.calendar.copy()
        schedule[~primary.active, 4] *= 0.5
        schedule[~primary.active, 7] *= 0.5
        return Route(forecast.orders, forecast.permitted, schedule, forecast.active)
    require(len(orders) % 24 == 0 and not orders[:, 1].any(), "只允许单个补充意向")
    occupied = primary.orders.any(axis=1)
    boundary = orders[:, 0] == 0
    newly = allow.any(axis=1) & ~boundary
    reset = occupied | boundary
    hour = np.arange(len(orders))
    start = np.maximum.accumulate(np.where(newly & ~occupied, hour, -1))
    done = np.maximum.accumulate(np.where(reset, hour, -1))
    insertion = (start > done) & ~occupied & (start // 24 == hour // 24)
    require(
        not (occupied & insertion).any()
        and np.array_equal(orders[insertion, 0], orders[start[insertion], 0]),
        "持有期交叉或复用已经取消的入场",
    )
    selected = np.where(insertion[:, None], orders, primary.orders)
    permit = np.where(insertion[:, None], allow, primary.permitted)
    days = primary.calendar.copy()
    days[~primary.active, 0] = 0
    days[:-1, 0][~primary.active[1:]] = 0
    days[insertion[23::24], 0] = 0
    return Route(selected, permit, days, np.ones(len(days), bool))


def timeline_blocked(old, new):
    left = old[old[:, 6] == 0]
    right = new[new[:, 6] == 0]

    def index(items):
        return {(int(v[0]), int(v[1]), int(np.sign(v[2]))): abs(v[2]) for v in items}

    a = index(left)
    b = index(right)
    require(len(a) == len(left) and len(b) == len(right), "相同入场重复")
    common = a.keys() & b.keys()
    return [
        len(left),
        len(right),
        len(common),
        len(a) - len(common),
        len(b) - len(common),
        sum(abs(a[k] - b[k]) > 1e-6 for k in common),
    ]
