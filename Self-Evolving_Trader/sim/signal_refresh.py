from __future__ import annotations

import numpy as np

from .feedback import require
from .risk_paths import Route


def change_at(mark, decision, entry, lag):
    require(
        mark.ndim == 4
        and mark.shape[1] == 60
        and mark.shape[3] == 4
        and 0 < decision < entry - lag <= 60
        and lag >= 0,
        "行情截点无效",
    )
    a = mark[:, decision - 1, :, 3]
    b = mark[:, entry - lag - 1, :, 3]
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    return np.divide(b, a, out=np.full_like(a, np.nan, dtype=float), where=ok) - 1


def movement(values, minimum):
    usable = np.isfinite(values)
    count = usable.sum(1)
    median = np.ma.median(np.ma.masked_invalid(values), axis=1).filled(np.nan)
    median[count < minimum] = np.nan
    breadth = (
        np.column_stack([np.sum(values > 0, axis=1), np.sum(values < 0, axis=1)])
        / np.maximum(count, 1)[:, None]
    )
    return median, breadth, count


def guard(route, values, aggregate, params, minimum):
    own, market, share, absolute, _ = params
    require(
        len(route.orders) == len(values)
        and route.permitted.shape == values.shape
        and len(route.orders) % 24 == 0,
        "目标与市场时间未对齐",
    )
    median, breadth, count = aggregate
    rows, slots = np.nonzero(route.orders)
    target = route.orders[rows, slots]
    side = np.sign(target)
    cols = abs(target) - 1
    delta = values[rows, cols]
    wide = median[rows]
    fraction = breadth[rows, (side > 0).astype(int)]
    direct = abs(delta) if absolute else -side * delta
    adverse = abs(wide) if absolute else -side * wide
    if absolute:
        fraction = breadth[rows].max(1)
    active = route.permitted[rows, cols] > 0
    single = (own > 0) & (direct >= own)
    joint = (market > 0) & (adverse >= market) & (fraction >= share) & (count[rows] >= minimum)
    unknown = (~np.isfinite(delta)) & ((own > 0) | (market > 0))
    triggered = active & (single | joint | unknown)
    mask = np.zeros(len(values), bool)
    mask[rows[triggered]] = True
    changed = route.permitted.copy()
    changed[mask] = 0
    evidence = np.column_stack(
        [rows, cols, side, delta, wide, fraction, count[rows], single, joint, unknown]
    )[triggered]
    require(
        np.array_equal(route.permitted[~mask], changed[~mask]) and not changed[mask].any(),
        "无关开仓权限发生变化",
    )
    return Route(route.orders, changed, route.calendar, route.active), mask, evidence
