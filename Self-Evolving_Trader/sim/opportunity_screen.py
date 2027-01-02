from __future__ import annotations

import numpy as np
from numba import njit

from .feedback import require


def contexts(x, level):
    s = x.shape[:2]
    require(x.shape[2] >= 70 and s[1] == 40 and level > 0, "合约方向资料不符")
    fixed = x[:, :, 1]
    recent = x[:, :, 7]
    oi = x[:, :, 28]
    market = x[:, :, 51]
    trend = x[:, :, 17]
    return np.stack(
        [
            np.ones(s, bool),
            fixed > 0,
            fixed < 0,
            (oi > 0) & (recent > 0),
            (oi < 0) & (x[:, :, 57] > 0),
            (recent > 0) & (market > 0),
            (trend > 0) & (x[:, :, 5] < 0),
            x[:, :, 20] > level,
            fixed == 0,
        ]
    )


@njit(cache=True)
def top_signal(scores, mask, banned, side):
    n, width = scores.shape
    best = np.full(n, np.nan)
    ticket = np.zeros(n, np.int8)
    for h in range(n):
        peak = -np.inf
        for k in range(width):
            direction = k % 2 * 2 - 1
            if (side and direction != side) or not mask[h, k] or banned[h, k // 2]:
                continue
            v = scores[h, k]
            if np.isfinite(v) and v > peak:
                peak = v
                best[h] = v
                ticket[h] = direction * (k // 2 + 1)
    return best, ticket


@njit(cache=True)
def cutoffs(best, quantiles, period, minimum):
    days = len(best) // 24
    result = np.full((days, len(quantiles)), np.inf)
    for day in range(period, days):
        raw = best[(day - period) * 24 : day * 24]
        part = raw[np.isfinite(raw)]
        if len(part) < minimum:
            continue
        part.sort()
        for k, q in enumerate(quantiles):
            v = q * (len(part) - 1)
            index = int(v)
            result[day, k] = part[index] + (v - index) * (part[min(len(part) - 1, index + 1)] - part[index])
    return result


@njit(cache=True)
def openings(best, ticket, boundary, hold, count):
    d = len(best) // 24
    entries = np.zeros(len(best), np.int8)
    for day in range(d):
        t = day * 24
        end = t + 24
        attempts = 0
        while t < end and attempts < count:
            if ticket[t] != 0 and best[t] >= boundary[day]:
                entries[t] = ticket[t]
                t += hold + 1
                attempts += 1
            else:
                t += 1
    return entries


@njit(cache=True)
def inspect_days(orders, net, code, slot, first, last, take, stop):
    stats = np.zeros((2, 16))
    stats[:, 8] = np.inf
    stats[:, 9] = -np.inf
    series = np.zeros(2, np.int64)
    for day in range(first, last):
        for e in range(2):
            v = stats[e]
            earned = 0.0
            valid = True
            for h in range(day * 24, day * 24 + 24):
                pick = orders[h]
                if not pick:
                    continue
                j = abs(pick) - 1
                side = 1 if pick > 0 else 0
                status = code[e, h, j, side, slot]
                assert status != -2
                v[0] += 1
                if status < 0:
                    v[1] += 1
                    continue
                if status > 0:
                    v[2 + status] += 1
                    valid = False
                    break
                v[2] += 1
                earned += net[e, h, j, side, slot]
                if earned >= take or earned <= -stop:
                    break
            if not valid:
                series[e] = 0
                continue
            v[6] += earned
            v[7] += int(earned > 0)
            v[8] = min(v[8], earned)
            v[9] = max(v[9], earned)
            v[10] += int(earned >= take)
            series[e] = series[e] + 1 if earned >= take else 0
            v[11] = max(v[11], series[e])
            v[12 + min(2, 3 * (day - first) // (last - first))] += earned
            v[15] += 1
    return stats


def select_candidates(data, policies, minimum):
    require(data.ndim == 3 and data.shape[1:] == (2, 16) and len(policies) == len(data), "筛选口径变化")
    eligible = (data[:, :, 3:6].sum((1, 2)) == 0) & (data[:, :, 2].min(1) >= minimum)
    low = data[:, :, 6].min(1)
    block = data[:, :, 12:15].min((1, 2))
    rank = low + 0.5 * block
    chosen = []
    for k in sorted(set(policies[:, 0])):
        idx = np.flatnonzero((policies[:, 0] == k) & eligible)
        if len(idx):
            chosen.append(int(idx[np.argmax(rank[idx])]))
    return chosen, eligible, rank
