from __future__ import annotations
import math
import numpy as np
from numba import njit


@njit(cache=True)
def estimate(target, reference, tick, step, minimum, floor, sign, drift):
    if reference <= 0.0 or tick <= 0.0 or step <= 0.0 or not math.isfinite(reference):
        return 0.0, 0.0
    size = math.floor(target / (reference * (1.0 + drift)) / step + 1.0e-10) * step
    limit = (
        math.floor(reference * (1.0 + drift) / tick + 1.0e-10) * tick
        if sign > 0
        else math.ceil(reference * (1.0 - drift) / tick - 1.0e-10) * tick
    )
    if size < minimum - step * 1.0e-7 or size * min(limit, reference) < floor * 1.0002:
        return 0.0, limit
    return size * sign, limit


@njit(cache=True)
def execution(feed, side, tick, slip):
    volume = feed[1 + side]
    if volume <= 0.0:
        return 0.0, 0.0
    vwap = feed[3 + side] / volume
    spread = max(0.0002 * vwap, tick * 0.5)
    change = spread + vwap * slip
    return (vwap + change if side else vwap - change), volume


@njit(cache=True)
def priority(
    weights,
    allowed,
    observed,
    lot,
    reference,
    ticks,
    rule,
    desired,
    limits,
    stats,
    sequence,
    unit,
    threshold,
    drift,
):
    desired[:] = 0.0
    limits[:] = 0.0
    for side in range(2):
        if (rule == 1 and side == 0) or (rule in (2, 3) and side == 1):
            continue
        sign = 1 if side == 0 else -1
        leader = -1
        highest = -1.0
        requested = 0.0
        bound = 0.0
        for rank in range(len(sequence)):
            j = sequence[rank]
            score = sign * weights[j]
            if score < threshold or not allowed[j]:
                continue
            if rule in (3, 4) and not observed[j]:
                continue
            if score <= highest + 1.0e-10:
                continue
            size, price = estimate(unit, reference[j], ticks[j], lot[0, j], lot[1, j], lot[2, j], sign, drift)
            if size == 0.0:
                stats[0] += 1
                continue
            leader = j
            highest = score
            requested = size
            bound = price
        if leader >= 0:
            desired[leader] = requested
            limits[leader] = bound
            stats[1] += 1


@njit(cache=True)
def run(
    clock,
    spans,
    lot,
    hour,
    tape,
    marks,
    rank,
    risk,
    spot,
    ordered,
    settings,
    initial,
    initial_day,
    previous_ref,
    previous_pause,
    record,
):
    option, unit, minute, cost, slide, cut, profit, fall, trade_cap, drift, entry, exit_delay = settings
    fee = cost / 10000.0
    slip = slide / 10000.0
    opening = int(minute)
    limit_move = drift / 10000.0
    n = len(hour)
    nav = np.zeros(n * 60)
    results = np.zeros((n, 20))
    account = np.zeros((n, 16))
    count = np.zeros(20)
    events = np.zeros((max(200, n * 8) if record else 1, 15))
    used = 0
    cash = initial
    current_day = initial_day
    start_cash = previous_ref
    locked = previous_pause
    total = initial
    worst_seen = initial
    peak = initial
    day_maxloss = 0.0
    last_valid = True
    for m in range(12):
        first, last = spans[m]
        position = np.zeros(20)
        basis = np.zeros(20)
        desired = np.zeros(20)
        limits = np.zeros(20)
        prior = np.zeros(20)
        prior_exit = np.zeros(20)
        started = np.zeros(20, dtype=np.int64)
        closing = np.zeros(20, dtype=np.int64)
        close_at = np.zeros(20, dtype=np.int64)
        trigger = np.zeros(20)
        denom = lot[m]
        for h in range(first, last):
            state = hour[h]
            open_hour = clock[h]
            mark_before = total
            blocked = np.zeros(20, dtype=np.bool_)
            gross = 0.0
            for j in range(20):
                if position[j] != 0.0:
                    payment = position[j] * state[j, 2]
                    cash -= payment
                    account[h, 3] += payment
                    results[h, j] -= payment
                if state[j, 5] <= 0.0 and position[j] != 0.0:
                    trade = position[j]
                    value = abs(trade) * state[j, 0]
                    charge = value * (0.002 + fee + slip + 0.0002)
                    adjustment = trade * (state[j, 0] - basis[j]) - charge
                    cash += adjustment
                    results[h, j] += adjustment
                    account[h, 2] += charge
                    account[h, 5] += value
                    count[15] += 1
                    position[j] = 0.0
                    closing[j] = 0
            for k in range(60):
                stamp = open_hour + k * 60
                day = (stamp + 28800) // 86400
                if day != current_day:
                    current_day = day
                    start_cash = total
                    locked = False
                tape_row = tape[h, k]
                if k == opening:
                    reference = tape[h, k - 1, :, 0]
                    allowed = (state[:, 5] > 0.0) & ((rank[h] >= 0.0) | (risk[h] <= 0.0))
                    priority(
                        rank[h],
                        allowed,
                        spot[h],
                        denom,
                        reference,
                        state[:, 4],
                        option,
                        desired,
                        limits,
                        count,
                        ordered[m],
                        unit,
                        entry,
                        limit_move,
                    )
                final = h + 1 == last and k >= 18
                if final or locked or k == opening:
                    for j in range(20):
                        if position[j] == 0.0 or closing[j]:
                            continue
                        if final or locked or desired[j] * position[j] <= 0.0:
                            closing[j] = 5 if final else (4 if locked else 1)
                            close_at[j] = stamp
                for j in range(20):
                    if not closing[j] or stamp < close_at[j]:
                        continue
                    q = position[j]
                    assert q != 0.0
                    side = int(q < 0.0)
                    px, liquid = execution(tape_row[j], side, state[j, 4], slip)
                    step = denom[0, j]
                    if not 0.0 < px < np.inf or math.floor(liquid * trade_cap / step + 1.0e-9) <= 0:
                        count[8] += 1
                        continue
                    qty = min(abs(q), math.floor(liquid * trade_cap / step + 1.0e-9) * step)
                    if closing[j] in (2, 3):
                        px = min(px, trigger[j]) if q > 0.0 else max(px, trigger[j])
                    sold = math.copysign(qty, q)
                    charge = qty * px * fee
                    amount = sold * (px - basis[j])
                    cash += amount - charge
                    results[h, j] += amount - charge
                    account[h, 2] += charge
                    account[h, 5] += qty * px
                    account[h, 6] += 1
                    count[int(closing[j]) + 8] += 1
                    if record:
                        assert used < len(events)
                        events[used, :] = np.array(
                            [
                                float(stamp),
                                float(j),
                                float(closing[j]),
                                -sold,
                                px,
                                charge,
                                basis[j],
                                trigger[j],
                                amount - charge,
                                float(started[j]),
                                float(close_at[j]),
                                cash,
                                liquid,
                                1.0 if locked else 0.0,
                                q,
                            ]
                        )
                        used += 1
                    blocked[j] = True
                    position[j] -= sold
                    if abs(position[j]) < step * 1.0e-7:
                        position[j] = 0.0
                        closing[j] = 0
                        trigger[j] = 0.0
                if k == opening and not locked and not final and last_valid:
                    for j in range(20):
                        q = desired[j]
                        if not q or blocked[j] or position[j]:
                            continue
                        side = int(q > 0.0)
                        direction = 1.0 if q > 0.0 else -1.0
                        reserved = 0.0
                        copied = False
                        for a in range(20):
                            if position[a] * direction > 0.0:
                                copied = True
                            reserved += abs(position[a]) * prior[a]
                        if copied:
                            continue
                        px, volume = execution(tape_row[j], side, state[j, 4], slip)
                        if not 0.0 < px < np.inf or (px - limits[j]) * direction > 1.0e-9:
                            count[2] += 1
                            continue
                        step = denom[0, j]
                        qty = min(abs(q), math.floor(volume * trade_cap / step + 1.0e-9) * step)
                        if qty < denom[1, j] - step * 1.0e-7 or qty * px < denom[2, j]:
                            count[3] += 1
                            continue
                        assert qty * reference[j] * (1.0 + limit_move) <= unit + 1.0e-6
                        if qty * px > 8.0 or reserved + qty * px > 16.0 or reserved + qty * px > cash * 0.65:
                            count[4] += 1
                            continue
                        tick = state[j, 4]
                        stop = px * (1.0 - direction * cut)
                        take = px * (1.0 + direction * profit)
                        stop = (
                            math.ceil(stop / tick - 1.0e-9) if q > 0.0 else math.floor(stop / tick + 1.0e-9)
                        ) * tick
                        take = (
                            math.floor(take / tick + 1.0e-9) if q > 0.0 else math.ceil(take / tick - 1.0e-9)
                        ) * tick
                        if (stop - px) * direction >= 0 or (take - px) * direction <= 0:
                            continue
                        charge = qty * px * fee
                        cash -= charge
                        results[h, j] -= charge
                        position[j] = direction * qty
                        prior[j] = px
                        basis[j] = px
                        started[j] = stamp
                        account[h, 2] += charge
                        account[h, 4] += qty * px
                        account[h, 7] += 1
                        count[5] += 1
                        if record:
                            assert used < len(events)
                            events[used, :] = np.array(
                                [
                                    float(stamp),
                                    float(j),
                                    0.0,
                                    direction * qty,
                                    px,
                                    charge,
                                    stop,
                                    take,
                                    -charge,
                                    float(stamp),
                                    float(stamp),
                                    cash,
                                    volume,
                                    1.0 if locked else 0.0,
                                    limits[j],
                                ]
                            )
                            used += 1

                total = cash
                gross = 0.0
                mark_valid = True
                for j in range(20):
                    q = position[j]
                    current = 0.0
                    if q != 0.0:
                        tick = state[j, 4]
                        low = marks[h, k, j, 2]
                        high = marks[h, k, j, 1]
                        mid = marks[h, k, j, 3]
                        if not (0.0 < low <= mid <= high and math.isfinite(high)):
                            mark_valid = False
                            count[6] += 1
                            current = prior_exit[j]
                            gross += abs(q) * prior[j]
                        else:
                            prior[j] = mid
                            reserve = abs(q) * (mid * (fee + slip) + max(0.0002 * mid, tick / 2.0))
                            gross += abs(q) * mid
                            current = q * (mid - basis[j]) - reserve
                            side = 1.0 if q > 0.0 else -1.0
                            adverse = low if q > 0.0 else high
                            stress = abs(q) * basis[j] + q * (adverse - basis[j]) - reserve
                            if stress <= 0.0:
                                count[14] += 1
                            if not closing[j] and stamp >= started[j]:
                                stop = basis[j] * (1.0 - side * cut)
                                profit_px = basis[j] * (1.0 + side * profit)
                                stop = (
                                    math.ceil(stop / tick - 1.0e-9)
                                    if q > 0.0
                                    else math.floor(stop / tick + 1.0e-9)
                                ) * tick
                                take = (
                                    math.floor(profit_px / tick + 1.0e-9)
                                    if q > 0.0
                                    else math.ceil(profit_px / tick - 1.0e-9)
                                ) * tick
                                bad = low <= stop if q > 0.0 else high >= stop
                                good = (high >= take if q > 0.0 else low <= take) and stamp > started[j]
                                if bad or good:
                                    closing[j] = 2 if bad else 3
                                    close_at[j] = stamp + 60 * int(exit_delay)
                                    trigger[j] = stop if bad else take
                                    if bad and good:
                                        count[7] += 1
                    total += current
                    results[h, j] += current - prior_exit[j]
                    prior_exit[j] = current
                assert total > 0.0
                if mark_valid:
                    peak = max(peak, total)
                    worst_seen = min(worst_seen, total)
                    day_maxloss = max(day_maxloss, start_cash - total)
                    if start_cash - total >= fall and not locked:
                        locked = True
                        count[16] += 1
                    nav[h * 60 + k] = total
                    account[h, 8] = max(account[h, 8], gross)
                    account[h, 9] = max(account[h, 9], start_cash - total)
                else:
                    nav[h * 60 + k] = np.nan
                last_valid = mark_valid
                if locked:
                    account[h, 10] += 1
                if gross > 0.0:
                    account[h, 11] += 1
            account[h, 0] = mark_before
            account[h, 1] = total
            account[h, 12] = gross
            account[h, 13] = cash
            account[h, 14] = float(current_day)
            account[h, 15] = start_cash
            assert abs((total - mark_before) - results[h].sum()) < 1.0e-6
        if last > first and np.any(position != 0.0):
            return 1, last - 1, cash, results, account, nav, count, events[:used]
    count[17] = day_maxloss
    count[18] = worst_seen
    count[19] = peak
    return 0, n - 1, total, results, account, nav, count, events[:used]
