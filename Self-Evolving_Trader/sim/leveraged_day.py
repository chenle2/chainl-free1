from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True)
def quote(tape, side, tick, slip):
    take = 1 if side > 0 else 0
    quantity = tape[1 + take]
    if not 0 < quantity < np.inf:
        return 0.0, 0.0
    mid = tape[3 + take] / quantity
    if not 0 < mid < np.inf:
        return 0.0, 0.0
    return mid + side * (mid * slip + max(mid * 0.0002, tick / 2)), quantity


@njit(cache=True)
def coverage(entry, q, worst, debit, leverage, maintenance, tick, fee, slip):
    if not 0 < worst < np.inf:
        return -np.inf
    cost = worst * (fee + slip) + max(0.0002 * worst, tick / 2)
    margin = abs(q) * entry / leverage
    return margin + (worst - entry) * q - max(0.0, debit) - abs(q) * (worst * maintenance + cost)


@njit(cache=True)
def capacity(cash, initial, fraction):
    return min(cash, initial) + fraction * max(0.0, cash - initial)


@njit(cache=True)
def simulate(
    clock, ranges, lots, market, tape, mark, selected, allows, config, begin, end, state, first_day, days
):
    (
        initial,
        leverage,
        multiplier,
        fraction,
        maintenance,
        limit,
        stop,
        loss,
        delay,
        waiting,
        fee,
        slip,
        part,
        drift,
        offset,
    ) = config
    wallet, opening, locked, peak, largest = state
    names = np.full(2, -1, dtype=np.int64)
    qty = np.zeros(2)
    cost = np.zeros(2)
    basis = np.zeros(2)
    protect = np.zeros(2)
    reason = np.zeros(2, dtype=np.int64)
    due = np.zeros(2, dtype=np.int64)
    month = 0
    for h in range(begin, end):
        while h >= ranges[month, 1]:
            month += 1
        lot = lots[month]
        local = (clock[h] + int(offset)) // 86400 - first_day
        hour = ((clock[h] + int(offset)) // 3600) % 24
        if hour == 0:
            assert not np.any(qty)
            opening = wallet
            locked = 0.0
            days[local, 0] = opening
        boundary = hour == 23 or h + 1 == ranges[month, 1]
        for k in range(2):
            j = names[k]
            if j < 0:
                continue
            charge = qty[k] * market[h, j, 2]
            if not np.isfinite(charge):
                return 2, h, 0
            cost[k] += charge
            wallet -= charge
            days[local, 4] += charge
        for minute in range(60):
            stamp = clock[h] + 60 * minute
            closing = boundary and minute >= 50
            signal = minute == delay
            blocked0 = -1
            blocked1 = -1
            for k in range(2):
                j = names[k]
                if j < 0:
                    continue
                side = 1 if qty[k] > 0 else -1
                tick = market[h, j, 4]
                low, high = mark[h, minute, j, 2], mark[h, minute, j, 1]
                mid = mark[h, minute, j, 3]
                if not 0 < low <= mid <= high < np.inf:
                    return 2, h, minute
                worst = low if side == 1 else high
                buffer = coverage(basis[k], qty[k], worst, cost[k], leverage, maintenance, tick, fee, slip)
                days[local, 11] = min(buffer, days[local, 11])
                if buffer <= 0:
                    return 1, h, minute
                desired = side * (j + 1)
                removed = signal and selected[h, 0] != desired and selected[h, 1] != desired
                if not reason[k] and (closing or locked or removed):
                    reason[k] = 3 if closing else 4 if locked else 1
                    due[k] = stamp
                if not reason[k] or stamp < due[k]:
                    continue
                px, volume = quote(tape[h, minute, j], -side, tick, slip)
                step = lot[0, j]
                available = math.floor(volume * part / step + 1e-9) * step
                filled = min(abs(qty[k]), available)
                if not 0 < px < np.inf or filled <= 0:
                    continue
                if reason[k] == 2:
                    px = min(px, protect[k]) if side > 0 else max(px, protect[k])
                gross = filled * side * (px - basis[k])
                charged = px * filled * fee
                wallet += gross - charged
                days[local, 2] += gross
                days[local, 3] += charged
                days[local, 6] += 1
                days[local, 8] += int(reason[k] == 2)
                cost[k] *= max(0.0, 1 - filled / abs(qty[k]))
                qty[k] -= filled * side
                if abs(qty[k]) < step * 1e-7:
                    qty[k] = 0.0
                    names[k] = -1
                    reason[k] = 0
                    cost[k] = 0.0
                if k == 0:
                    blocked0 = j
                else:
                    blocked1 = j
            if wallet <= 0:
                return 1, h, minute
            if signal and not locked and not closing:
                if wallet - opening <= -loss * opening or wallet - opening >= limit:
                    locked = 1.0
                weight = 0.0
                for slot in range(2):
                    value = selected[h, slot]
                    if value and allows[h, abs(value) - 1] > 0:
                        weight += 1.0
                for slot in range(2):
                    value = selected[h, slot]
                    if not value or locked:
                        continue
                    j = abs(value) - 1
                    if j == blocked0 or j == blocked1 or names[0] == j or names[1] == j or not allows[h, j]:
                        continue
                    if names[0] >= 0 and names[1] >= 0:
                        continue
                    side = 1 if value > 0 else -1
                    reference = tape[h, minute - 1, j, 0]
                    tick = market[h, j, 4]
                    step = lot[0, j]
                    if not 0 < reference < np.inf or not 0 < tick < np.inf or not 0 < step < np.inf:
                        continue
                    used = abs(qty[0]) * basis[0] + abs(qty[1]) * basis[1]
                    sizing = capacity(min(wallet, opening), initial, fraction)
                    budget = max(0.0, min(sizing * multiplier - used, sizing * multiplier / max(1.0, weight)))
                    size = math.floor(budget / (reference * (1 + drift) * step) + 1e-9) * step
                    lower = math.ceil(reference * (1 - drift) / tick - 1e-10) * tick
                    upper = math.floor(reference * (1 + drift) / tick + 1e-10) * tick
                    px, volume = quote(tape[h, minute, j], side, tick, slip)
                    if not 0 < px < np.inf or (px > upper if side > 0 else px < lower):
                        days[local, 14] += 1
                        continue
                    filled = min(size, math.floor(volume * part / step + 1e-9) * step)
                    if filled < lot[1, j] or filled * min(px, reference) < lot[2, j] * 1.0002 or filled <= 0:
                        days[local, 15] += 1
                        continue
                    notional = filled * px
                    if (
                        used + notional
                    ) / leverage + notional * fee > wallet or used + notional > sizing * multiplier + 1e-6:
                        days[local, 15] += 1
                        continue
                    stop_px = px * (1 - stop * side)
                    stop_px = (
                        math.ceil(stop_px / tick - 1e-9) * tick
                        if side > 0
                        else math.floor(stop_px / tick + 1e-9) * tick
                    )
                    prior = mark[h, minute - 1, j, 3]
                    if not 0 < prior < np.inf or side * (prior - stop_px) <= 0 or side * (px - stop_px) <= 0:
                        continue
                    entry_fee = notional * fee
                    if (
                        coverage(
                            px, filled * side, stop_px, entry_fee, leverage, maintenance, tick, fee, slip
                        )
                        <= 0
                    ):
                        days[local, 16] += 1
                        continue
                    k = 0 if names[0] < 0 else 1
                    names[k] = j
                    qty[k] = side * filled
                    cost[k] = entry_fee
                    basis[k] = px
                    wallet -= entry_fee
                    protect[k] = stop_px
                    days[local, 3] += entry_fee
                    days[local, 5] += 1
                    days[local, 7] += notional
                    days[local, 10] = max(days[local, 10], used + notional)
            equity = wallet
            for k in range(2):
                j = names[k]
                if j < 0:
                    continue
                side = 1 if qty[k] > 0 else -1
                tick = market[h, j, 4]
                low, high = mark[h, minute, j, 2], mark[h, minute, j, 1]
                mid = mark[h, minute, j, 3]
                if not 0 < low <= mid <= high < np.inf:
                    return 2, h, minute
                adverse = low if side > 0 else high
                buffer = coverage(basis[k], qty[k], adverse, cost[k], leverage, maintenance, tick, fee, slip)
                days[local, 11] = min(days[local, 11], buffer)
                if buffer <= 0:
                    return 1, h, minute
                reserve = abs(qty[k]) * (mid * (fee + slip) + max(0.0002 * mid, tick / 2))
                equity += qty[k] * (mid - basis[k]) - reserve
                if not reason[k] and (adverse - protect[k]) * side <= 0:
                    reason[k] = 2
                    due[k] = stamp + int(waiting) * 60
            if equity <= 0:
                return 1, h, minute
            peak = max(peak, equity)
            largest = max(largest, 1 - equity / peak)
            days[local, 9] = max(days[local, 9], opening - equity)
            if not locked and (equity - opening >= limit or equity - opening <= -loss * opening):
                locked = 1.0
                days[local, 12] = 1 if equity > opening else -1
            if closing and not qty[0] and not qty[1]:
                break
        if boundary and (qty[0] or qty[1]):
            return 3, h, 59
        if hour == 23:
            days[local, 1] = wallet
            days[local, 13] = wallet - opening
            assert abs(days[local, 13] - days[local, 2] + days[local, 3] + days[local, 4]) < 1e-6
    state[:] = np.array([wallet, opening, locked, peak, largest])
    return 0, -1, -1
