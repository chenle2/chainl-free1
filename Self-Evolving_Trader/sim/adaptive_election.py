from __future__ import annotations

import numpy as np
from numba import njit

from .feedback import require


@njit(cache=True)
def daily_proxy(orders, slot, values, states, goal, loss):
    assert len(orders) % 24 == 0
    days = len(orders) // 24
    out = np.zeros((days, 2))
    traded = np.zeros((days, 2), np.bool_)
    for t in range(len(orders)):
        v = orders[t]
        if not v:
            continue
        day = t // 24
        j = abs(v) - 1
        side = int(v > 0)
        for e in range(2):
            if not -loss < out[day, e] < goal:
                continue
            flag = states[e, t, j, side, slot]
            assert flag != -2
            if flag > 0:
                out[day, e] = np.nan
            if flag == 0:
                traded[day, e] = True
                out[day, e] += values[e, t, j, side, slot]
    return out, traded


@njit(cache=True)
def best_for_group(profits, traded, participate, splits, limits, minimum):
    groups = len(splits) - 1
    n = len(limits)
    index = np.full((n, groups), -1, np.int32)
    best = np.full((n, groups), -np.inf)
    for t in range(n):
        left, right, trim = limits[t]
        for g in range(groups):
            for k in range(splits[g], splits[g + 1]):
                value = np.inf
                for e in range(2):
                    total = 0.0
                    square = 0.0
                    peak = 0.0
                    active = 0
                    valid = True
                    for i in range(left, right):
                        if not participate[i]:
                            continue
                        x = profits[k, i, e]
                        if not np.isfinite(x):
                            valid = False
                            break
                        if not traded[k, i, e]:
                            continue
                        total += x
                        square += x * x
                        peak = max(peak, x)
                        active += 1
                    revised = total - trim * peak
                    if not valid or revised <= 0.0 or active < minimum or square <= 0.0:
                        value = -np.inf
                        break
                    value = min(value, revised / np.sqrt(square))
                if value > best[t, g]:
                    best[t, g] = value
                    index[t, g] = k
    return index, best


def schedule(first, n, step, window, embargo, trim):
    require(first > 0 and n > first and step > 0 and window > embargo >= 1, "时间区间无效")
    cut = np.arange(first, n, step, dtype=np.int64)
    limits = np.column_stack(
        [np.maximum(first, cut - window), np.maximum(first, cut - embargo), np.full(len(cut), int(trim))]
    )
    limits[:, 1] = np.maximum(limits[:, 1], limits[:, 0])
    return cut, limits


@njit(cache=True)
def consensus(intents, duration, cut, indices, scores, step, required):
    length = intents.shape[1]
    chosen = np.zeros(length, np.int8)
    horizon = np.zeros(length, np.int8)
    votes = np.zeros(length, np.int8)
    winners = np.full(length, -1, np.int32)
    stop = 0
    for r in range(len(cut)):
        left = 24 * cut[r]
        for h in range(left, min(length, left + 24 * step)):
            if h < stop:
                continue
            best = 0
            size = 0
            champion = -1
            rating = -np.inf
            tie = False
            for j in range(indices.shape[1]):
                k = indices[r, j]
                if k < 0:
                    continue
                pick = intents[k, h]
                if pick == 0:
                    continue
                count = 0
                for other in indices[r]:
                    if other >= 0 and intents[other, h] == pick:
                        count += 1
                if count > size:
                    size = count
                    best = pick
                    champion = k
                    rating = scores[r, j]
                    tie = False
                elif count == size:
                    if best != pick:
                        tie = True
                    elif scores[r, j] > rating:
                        champion = k
                        rating = scores[r, j]
            if size < required or tie:
                continue
            chosen[h] = best
            horizon[h] = duration[champion]
            votes[h] = size
            winners[h] = champion
            stop = min((h // 24 + 1) * 24, h + duration[champion] + 1)
    return chosen, horizon, votes, winners
