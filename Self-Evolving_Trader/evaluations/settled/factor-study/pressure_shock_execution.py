from __future__ import annotations
import math
import numpy as np
from numba import njit
from sim.volume_allocation import match_volume
from pressure_engine import assigned, reduce20, allowance, charge, scheduled_price
from pressure_taper_engine import early_exit, guard_inventory


@njit(cache=True)
def protect(rule, wide, level):
    if rule == 0:
        return -1
    if rule == 1:
        return 0 if wide else -1
    if rule == 7:
        return 6 if wide else -1
    if rule == 8:
        return 3 if wide else -1
    if rule == 9:
        return 0 if level >= 2 else -1
    if rule != 3 and not wide:
        return -1
    if rule == 6:
        return min(6, level * 2) if level >= 1 else -1
    if level < 2:
        return -1
    if rule in (2, 3):
        return 2 * (level - 1)
    if rule == 4:
        return 3
    if rule == 5:
        return 6
    raise ValueError("缺少急跌风险处理规则")


@njit(cache=True)
def reduce_cap(current, last, level, step, minimum):
    if last >= 6:
        return 0.0
    result = math.floor(current / step * (6 - level) / (6 - max(last, 0)) + 1.0e-9) * step
    return result if result >= minimum else 0.0


@njit(cache=True)
def adjust_at(
    now,
    seen,
    observed,
    mode,
    matched,
    current,
    mark,
    step,
    minimum,
    expires,
    stage,
    cap,
    responses,
    age,
    counts,
):
    broad = observed[seen, 0] > 0 or observed[seen, 1] > 0 if seen >= 0 else False
    requested = 0.0
    pool = 0.0
    active = False
    for j in range(20):
        if now >= expires[j]:
            stage[j] = -1
            cap[j] = np.inf
        short = max(-current[j], 0.0)
        cap[j] = min(cap[j], short) if stage[j] >= 0 else np.inf
        level = protect(mode, broad, int(observed[seen, j + 2])) if seen >= 0 else -1
        if level >= 0:
            expires[j] = now + age
            if level > stage[j]:
                counts[0] += 1.0
                size = min(short, cap[j])
                if matched == 0:
                    next_size = reduce_cap(size, stage[j], level, step[j], minimum[j])
                    cap[j] = min(size, next_size)
                    if size > cap[j] + step[j] * 1.0e-7:
                        assert 0.0 < mark[j] < np.inf
                        requested += (size - cap[j]) * mark[j]
                        counts[1] += 1.0
                else:
                    cap[j] = size
                stage[j] = level
        active |= stage[j] >= 0
        if matched and short > 0.0 and 0.0 < mark[j] < np.inf:
            pool += min(short, cap[j]) * mark[j]
    if not matched:
        if mode == 2:
            responses[now] = requested
        counts[2] += requested
        return active
    requested = responses[now]
    if requested <= 0.0:
        return active
    share = min(1.0, requested / max(1.0e-10, pool))
    assigned_amount = 0.0
    for j in range(20):
        size = min(cap[j], max(-current[j], 0.0))
        if size <= 0.0 or not 0.0 < mark[j] < np.inf:
            continue
        lots = round(size / step[j])
        take = min(lots, round(lots * share))
        if take * step[j] < minimum[j] - step[j] * 1.0e-8:
            continue
        limit = (lots - take) * step[j]
        if limit < minimum[j]:
            limit = 0.0
        assigned_amount += (size - limit) * mark[j]
        stage[j] = max(0, stage[j])
        cap[j] = limit
        expires[j] = max(expires[j], now + age)
        counts[1] += 1.0
        active = True
    counts[2] += assigned_amount
    counts[3] += requested
    return active


@njit(cache=True)
def local_order(place, desired, cap, step, minimum, limit, window, feed, jump, regular, counts):
    goal = desired.copy() if regular else place.copy()
    for j in range(20):
        if cap[j] == np.inf or goal[j] >= -cap[j]:
            continue
        allowed = -cap[j]
        if place[j] < allowed - step[j] * 1.0e-7:
            counts[5] += 1.0
        goal[j] = allowed
    if regular:
        current, _, _, moves, _ = match_volume(
            place,
            goal,
            step,
            minimum,
            window[0],
            limit,
            0.25,
            0.01,
            window[1][:, jump : jump + 1],
            window[2][:, jump : jump + 1, :],
            window[3][:, jump : jump + 1, :],
        )
        return current, moves[:, 0]
    changes = np.zeros(20, dtype=np.int64)
    for j in range(20):
        requested = round((goal[j] - place[j]) / step[j])
        if requested <= 0 or requested * step[j] < minimum[j] - step[j] * 1.0e-7:
            continue
        assert place[j] < 0.0 and goal[j] <= 0.0
        volume = math.floor(0.01 * feed[j, 2] / step[j] + 1.0e-9)
        changes[j] = min(requested, volume)
    return place + changes * step, changes


@njit(cache=True)
def execute_hour(
    start,
    t,
    mode,
    matched,
    wait,
    age,
    observed,
    mark,
    feed,
    prior,
    requested,
    lot,
    limit,
    raw,
    lag,
    duration,
    deadline,
    expires,
    stage,
    cap,
    responses,
    counts,
):
    step, minimum, notional = lot[0], lot[1], lot[2]
    begin = t * 60
    active = expires.max() > begin
    earliest = max(start * 60, begin - 1 - wait)
    last = begin + deadline - 1 - wait
    if mode and last > earliest:
        for k in range(earliest, last):
            if active:
                break
            if mode == 3 or mode == 9:
                active = observed[k, 2:].max() >= 2
            else:
                active = observed[k, 0] > 0 or observed[k, 1] > 0
        if matched and not active:
            active = responses[begin : begin + deadline].max() > 0.0
    grid = np.zeros((20, 60), dtype=np.int64)
    if not active:
        cut = raw[:, lag : lag + duration]
        held, _, _, d, _ = match_volume(
            prior,
            requested,
            step,
            minimum,
            notional,
            limit,
            0.25,
            0.01,
            cut[:, :, 0],
            cut[:, :, 1:3],
            cut[:, :, 3:5],
        )
        grid[:, lag : lag + duration] = d
        return held, grid
    counts[6] += 1.0
    current = prior.copy()
    aim = requested.copy()
    previous = prior.copy()
    window = (notional, raw[:, :, 0], raw[:, :, 1:3], raw[:, :, 3:5])
    for k in range(deadline):
        now = begin + k
        seen = now - 1 - wait
        if seen < start * 60:
            seen = -1
        inside = lag <= k < lag + duration
        old = now - 1 if now > start * 60 else now
        enabled = adjust_at(
            now,
            seen,
            observed,
            mode,
            matched,
            current,
            mark[old],
            step,
            minimum,
            expires,
            stage,
            cap,
            responses,
            age,
            counts,
        )
        if not enabled and not inside:
            continue
        for j in range(20):
            if aim[j] < -cap[j]:
                if aim[j] < min(0.0, current[j]) - step[j] * 1.0e-7:
                    counts[4] += 1.0
                aim[j] = -cap[j]
        previous[:] = current
        current, change = local_order(
            previous, aim, cap, step, minimum, limit, window, feed[k], k, inside, counts
        )
        grid[:, k] = change
        for j in range(20):
            if change[j] == 0:
                continue
            if not inside:
                counts[7] += 1.0
            if stage[j] >= 0 and change[j] > 0 and previous[j] < 0.0:
                counts[8] += 1.0
            size = abs(change[j]) * step[j]
            assert size <= 0.01 * feed[k, j, 1 + int(change[j] > 0)] + step[j] * 1.0e-7
            assert abs(previous[j] + change[j] * step[j] - current[j]) <= step[j] * 1.0e-5
    return current, grid


@njit(cache=True)
def accounting(
    frame,
    old,
    after,
    step,
    reserve,
    orders,
    flow,
    prices,
    final,
    terminal,
    settled,
    offset,
    curve,
    stats,
    assets,
):
    op = frame[0]
    close = frame[1]
    vol = frame[3]
    tick = frame[4]
    fund = old * frame[2]
    expired = frame[5] == 0.0
    before = old * (op - frame[6]) + reserve - fund
    if expired:
        assert not after
    purchase = 0
    sale = 0
    for k in range(60):
        if orders[k] > 0:
            purchase += orders[k]
        else:
            sale -= orders[k]
    if old == 0.0 and after == 0.0 and reserve == 0.0 and purchase + sale == 0:
        return 0.0, 0.0
    if not expired:
        assert abs(old + (purchase - sale) * step - after) < step * 1.0e-5
    costs = 0.0
    current = old
    last_cost = 0.0
    settled_fee = 0.0
    total = round(abs(after) / step) if terminal else 0
    if total:
        avg = scheduled_price(final, -after, step, 0.01)
        if avg <= 0.0:
            return np.nan, np.nan
        last_cost = charge(-after, close, avg, vol, 2.0, 7.5)
    expired_fee = 0.0
    if expired and old != 0.0:
        expired_fee = allowance(abs(old) * op, op, vol, tick, 2.0, 7.5, 4.0) + abs(old) * op * 0.002
    for k in range(60):
        prior = current
        if expired and k == settled:
            costs += expired_fee
            stats[0] += abs(current) * op
            if current != 0.0:
                stats[3] += 1.0
            current = 0.0
        lots = orders[k]
        if lots:
            assert not expired and (not terminal or k < 18)
            qty = lots * step
            side = int(lots > 0)
            volume = flow[k, 1 + side]
            assert 0.0 < abs(qty) <= volume * 0.01 + step * 1.0e-7
            value = flow[k, 3 + side] / volume
            size = step * (purchase if lots > 0 else sale)
            signed = math.copysign(size, qty)
            price_effect = charge(signed, op, value, vol, 2.0, 7.5) * abs(qty) / size
            costs += price_effect
            stats[0] += abs(qty) * op
            stats[3] += 1.0
            current += qty
            if abs(current) < step * 1.0e-7:
                current = 0.0
        if terminal and k >= 18 and total:
            side = int(after < 0)
            offered = final[k - 18, side, 0]
            size = min(total, math.floor(0.01 * offered / step + 1.0e-9))
            if size:
                qty = -math.copysign(size * step, after)
                avg = final[k - 18, side, 1] / offered
                impact = charge(-after, close, avg, vol, 2.0, 7.5) * abs(qty / after)
                settled_fee += impact
                total -= size
                current += qty
                if abs(current) < step * 1.0e-7:
                    current = 0.0
                stats[0] += abs(qty) * close
                stats[3] += 1.0
        price = prices[k]
        if (current != 0.0 or prior != 0.0) and not 0.0 < price < np.inf:
            curve[offset + k] = np.nan
            continue
        anchor = before - costs - settled_fee
        if terminal and k >= 18:
            anchor += (after - current) * (close - op)
        if current != 0.0:
            anchor += current * (price - op) - allowance(
                abs(current) * price, price, vol, tick, 2.0, 7.5, 4.0
            )
        curve[offset + k] += anchor
    assert not total and abs(settled_fee - last_cost) < 1.0e-6
    if terminal:
        assert abs(current) < step * 1.0e-5
    else:
        assert abs(current - after) < step * 1.0e-5
    estimate = last_cost if terminal else allowance(abs(after) * close, close, vol, tick, 2.0, 7.5, 4.0)
    gain = before + after * (close - op) - costs - estimate
    stats[1] += costs + last_cost
    stats[2] += fund
    assets[0] = gain
    assets[1] = after
    assets[2] = costs + last_cost
    assets[3] = fund
    return gain, estimate


@njit(cache=True)
def enact(
    hour,
    raw,
    exits,
    lots,
    spans,
    weights,
    depth,
    risk,
    feed,
    mark,
    observed,
    initial,
    ceiling,
    lag,
    mode,
    paired,
    wait,
    age,
    responses,
    delivery,
    terminal,
):
    n = len(hour)
    cash = initial
    total = np.zeros(20)
    net = np.zeros(20)
    planned = np.zeros(20)
    pnl = np.zeros(n)
    trace = np.zeros((n, 20, 4))
    values = np.empty(n * 60)
    accounts = np.zeros((n, 4))
    counts = np.zeros((n, 9))
    flags = np.zeros(3)
    assert lag in (3, 10)
    assert len(observed) == n * 60 and len(responses) == n * 60 and len(mark) == n * 60
    for month in range(12):
        first, last = spans[month]
        prior = np.zeros(20)
        reserved = np.zeros(20)
        locked = np.zeros(20, dtype=np.bool_)
        expires = np.zeros(20, dtype=np.int64)
        stage = np.full(20, -1, dtype=np.int64)
        cap = np.full(20, np.inf)
        step = lots[month, 0]
        minimum = lots[month, 1]
        for t in range(first, last):
            end = t + 1 == last
            frame = hour[t]
            limit = 0.98 * min(cash, ceiling)
            for j in range(20):
                total[j] = abs(prior[j] * frame[j, 6])
            gross = reduce20(total)
            assigned(
                frame,
                prior,
                limit,
                weights[t],
                step,
                minimum,
                lots[month, 2],
                0.01,
                planned,
                True,
                True,
                gross,
            )
            early_exit(prior, planned, last - t, 8, 3, 1, 6, depth[t], step, minimum, locked)
            guard_inventory(prior, planned, risk[t], frame[:, 0], step, minimum, limit, 2, 0.05, flags)
            real = np.where(frame[:, 5] > 0.0, prior, 0.0)
            deadline = 18 if end else 60
            duration = min(15, deadline - lag)
            filled, orders = execute_hour(
                first,
                t,
                mode,
                paired,
                wait,
                age,
                observed,
                mark,
                feed[t],
                real,
                planned,
                lots[month],
                limit,
                raw[t],
                lag,
                duration,
                deadline,
                expires,
                stage,
                cap,
                responses,
                counts[t],
            )
            start = t * 60
            values[start : start + 60] = cash
            for j in range(20):
                net[j], reserved[j] = accounting(
                    frame[j],
                    prior[j],
                    filled[j],
                    step[j],
                    reserved[j],
                    orders[j],
                    feed[t, :, j],
                    mark[start : start + 60, j],
                    exits[month, j],
                    end,
                    terminal if t == delivery else 0,
                    start,
                    values,
                    accounts[t],
                    trace[t, j],
                )
                if not np.isfinite(net[j]):
                    return 1, t, j, pnl, values, accounts, trace, counts
            pnl[t] = reduce20(net)
            cash += pnl[t]
            if cash <= 0.0:
                return 2, t, -1, pnl, values, accounts, trace, counts
            if end:
                assert abs(values[start + 59] - cash) < 1.0e-5
            prior = filled
    return 0, -1, -1, pnl, values, accounts, trace, counts
