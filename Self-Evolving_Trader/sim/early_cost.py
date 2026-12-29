from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .feedback import require


@dataclass(frozen=True)
class Alerts:
    first: np.ndarray
    active: np.ndarray
    values: np.ndarray


def inventory(clock, events, columns):
    active = np.zeros((len(clock), columns), dtype=int)
    size = np.zeros_like(active, dtype=float)
    for j in range(columns):
        indices = np.flatnonzero(events[:, 1] == j)
        if not len(indices):
            continue
        block = events[indices]
        opening = block[:, 2] == 0.0
        after = block[:, 3] + np.where(opening, 0, block[:, 14])
        offset = np.searchsorted(block[:, 0], clock, side="left")
        size[:, j] = np.r_[0, after][offset]
        ids = np.maximum.accumulate(np.where(opening, indices + 1, 0))
        active[:, j] = np.where(abs(size[:, j]) > 1e-8, np.r_[0, ids][offset], 0)
    return active, size


def liquidation(prices, cost_tick, initial, units, fee, slip):
    spread = np.maximum(0.0002 * prices, cost_tick * 0.5)
    gross = units * (prices - initial) - abs(units) * (prices * slip + spread)
    charge = abs(units) * (initial + prices) * fee
    return gross, gross - charge


def observe(clock, events, marks, hour, cfg, length):
    delay = int(cfg[2])
    require(0 < delay < 60 and 0 < length < 60 - delay, "观察窗口异常")
    require(len(clock) == len(marks) == len(hour) and np.all(np.diff(events[:, 0]) >= 0), "成交时点顺序异常")
    columns = marks.shape[2]
    tick = clock + delay * 60
    ids, amounts = inventory(tick, events, columns)
    initial = np.flatnonzero(events[:, 2] == 0)
    rows = events[initial]
    slot = np.searchsorted(tick, rows[:, 0])
    require(np.array_equal(tick[slot], rows[:, 0]), "开仓不在调仓时点")
    counts = np.bincount(slot, minlength=len(tick))
    valid = slot + 1 < len(clock)
    h, data, ids_at_open = slot[valid], rows[valid], initial[valid] + 1
    j = data[:, 1].astype(int)
    q = data[:, 3]
    same = (ids[h + 1, j] == ids_at_open) & (abs(amounts[h + 1, j] - q) < 1e-8)
    early = marks[h, delay + length - 1, j, 3]
    latest = marks[h + 1, delay - 1, j, 3]
    same &= np.isfinite(early) & (early > 0) & np.isfinite(latest) & (latest > 0)
    h, j, q, data, early, latest = (x[same] for x in (h, j, q, data, early, latest))
    fee, slip = cfg[3] / 10000, cfg[4] / 10000
    gross, net = liquidation(early, hour[h, j, 4], data[:, 4], q, fee, slip)
    _, current = liquidation(latest, hour[h + 1, j, 4], data[:, 4], q, fee, slip)
    current -= q * hour[h + 1, j, 2]
    group, reverse, available = np.unique(h, return_inverse=True, return_counts=True)
    reverse = reverse.ravel()
    complete = available[reverse] == counts[h]
    both = complete & (counts[h] == 2)
    total_gross, total_net, total_now = [
        np.bincount(reverse, weights=x, minlength=len(group))[reverse] for x in (gross, net, current)
    ]
    combined = (total_gross >= 0) & (total_net < 0)
    tests = (
        both & combined & (total_now < 0),
        (gross >= 0) & (net < 0) & (current < 0),
        both & combined,
        net < 0,
        gross < 0,
        net > 0,
        (net < 0) & (current < 0),
        complete & combined & (total_now < 0),
    )
    first = np.zeros((len(tests), *ids.shape), dtype=bool)
    for i, mask in enumerate(tests):
        first[i, h[mask] + 1, j[mask]] = True
    active = np.maximum.accumulate(np.where(first, ids[None, :, :], 0), axis=1)
    flags = (active == ids[None, :, :]) & (active > 0)
    values = np.column_stack(
        [h, j, q, counts[h], complete, gross, net, current, total_gross, total_net, total_now, *tests]
    )
    return Alerts(first, flags * np.sign(amounts)[None, :, :], values)
