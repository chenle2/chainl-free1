from __future__ import annotations
import math
import numpy as np
from numba import njit
from sim.volume_allocation import match_volume

from pressure_engine import reduce20, assigned, charge, allowance, scheduled_price


@njit(cache=True)
def early_exit(old, goal, remaining, accel, pace, conditional, window, liquid, step, minimum, protected):
    change = False
    for j in range(20):
        cur = old[j]
        goal_now = goal[j]
        rate = pace if remaining <= accel else 2
        trigger = False
        if remaining <= 168:
            depth = liquid[j]
            old_ok = abs(cur) <= depth[int(cur < 0.0)] * remaining / rate
            new_ok = abs(goal_now) <= depth[int(goal_now < 0.0)] * remaining / rate
            trigger = not old_ok or not new_ok
            if trigger:
                protected[j] = True
        triggered = protected[j] or remaining <= window
        if triggered:
            speed = (rate if conditional == 0 or trigger else 2) if protected[j] else 1
            lots = round(abs(cur) / step[j])
            units = max(0, math.floor(lots * (remaining - speed) / remaining))
            keep = units * step[j]
            if keep < minimum[j] or cur * goal_now <= 0.0:
                keep = 0.0
            goal[j] = math.copysign(min(abs(goal_now), keep), cur)
        change |= abs(goal[j] - cur) > step[j] * 1.0e-7
    return change


@njit(cache=True)
def guard_inventory(previous, goal, risk, price, tick, minimum, limit, policy, maximum, change):
    rebalance = False
    for j in range(20):
        current = previous[j]
        request = goal[j]
        if risk[j] > 0.0 and request < 0.0:
            prior = max(0.0, -current)
            hold = prior
            if policy == 2 and prior <= 0.0:
                hold = maximum * limit / price[j]
            if policy in (3, 4):
                hold = maximum * limit / risk[j]
                if policy == 4:
                    hold = max(hold, prior)
            cap = math.floor(hold / tick[j] + 1.0e-9) * tick[j]
            keep = min(abs(request), cap)
            if keep < minimum[j]:
                keep = 0.0
            goal[j] = -keep
            assert abs(goal[j]) <= abs(request) + tick[j] * 1.0e-7
            if policy == 1 or (policy == 2 and prior > 0.0):
                assert keep <= prior + tick[j] * 1.0e-7
            if abs(request - goal[j]) > tick[j] * 1.0e-6:
                change[0] += 1.0
                change[1] += abs(request - goal[j]) * price[j]
                if abs(goal[j]) + tick[j] * 1.0e-7 < abs(current):
                    change[2] += 1.0
        rebalance = rebalance or abs(goal[j] - current) > tick[j] * 1.0e-7
    return rebalance


@njit(cache=True)
def opposite_capacity(levels, previous):
    result = np.empty(20)
    for j in range(20):
        result[j] = levels[j, int(previous[j] < 0)]
    return result


@njit(cache=True)
def adjusted(original, tilted, prior, price, budget, depth, mode, totals):
    if mode == 0:
        return original.copy()
    if mode == 1:
        return tilted.copy()
    result = original.copy()
    buys = np.zeros(20)
    sells = np.zeros(20)
    offered = 0.0
    required = 0.0
    available = 0.0
    requested = 0.0
    for j in range(20):
        diff = tilted[j] - original[j]
        if not diff:
            continue
        held = prior[j] * price[j] / budget
        if diff > 0.0:
            maximum = max(0.0, held + depth[j, 1] * price[j] / budget - original[j])
            buys[j] = min(diff, maximum) if mode in (3, 5) else diff
            required += buys[j]
            requested += diff
        else:
            maximum = max(0.0, original[j] - held + depth[j, 0] * price[j] / budget)
            sells[j] = min(-diff, maximum)
            offered += sells[j]
            available -= diff
    assert abs(available - requested) < 1.0e-8
    if requested <= 1.0e-9:
        return tilted.copy()
    realizable = min(required, offered)
    if mode == 2:
        result += buys - sells
    elif mode == 5:
        ratio = 1.0
        for j in range(20):
            planned = abs(tilted[j] - original[j])
            if planned > 1.0e-9:
                ratio = min(ratio, (sells[j] + buys[j]) / planned)
        result += (tilted - original) * ratio
    else:
        if realizable > 1.0e-12:
            result += buys * (realizable / required) - sells * (realizable / offered)
    if mode != 2:
        assert abs(result.sum() - original.sum()) < 1.0e-8
    assert np.abs(result).max() <= 0.2500001
    totals[0] += 1.0
    totals[1] += budget * requested
    totals[2] += budget * realizable
    totals[3] += budget * np.abs(result - tilted).sum()
    totals[4] += int(np.abs(result - tilted).sum() > 1.0e-8)
    return result


@njit(cache=True)
def simulate(
    hour,
    minute,
    exit_tape,
    lot,
    span,
    w,
    active,
    lag,
    settings,
    capture,
    window,
    accel,
    pace,
    conditional,
    liquid,
    shock,
    policy,
    maximum,
    changes,
    original,
    sizes,
    pairing,
    totals_pair,
):
    capital, unit, reinvest, commission, slip, spread, fraction, threshold = settings
    initial = capital
    n = hour.shape[0]
    pnl = np.zeros(n)
    exposure = np.zeros(n)
    portfolio = np.zeros((12, 20))
    statistics = np.zeros(18)
    detail = np.zeros((n if capture else 0, 20, 12))
    totals = np.empty(20)
    goal = np.empty(20)
    prior = np.empty(20)
    net = np.empty(20)
    avg = np.zeros(20)
    for month in range(12):
        start = span[month, 0]
        end = span[month, 1]
        old = np.zeros(20)
        protected = np.zeros(20, np.bool_)
        reserve = np.zeros(20)
        step = lot[month, 0]
        minimum = lot[month, 1]
        notional = lot[month, 2]
        for t in range(start, end):
            end_month = t == end - 1
            frame = hour[t]
            limit = 0.98 * (capital if reinvest == 1 else min(capital, unit))
            for j in range(20):
                totals[j] = abs(old[j] * frame[j, 6])
                prior[j] = old[j] if frame[j, 5] > 0 else 0.0
            gross = reduce20(totals)
            scheduled = active[t]
            do_trade = scheduled or gross > capital
            if do_trade:
                statistics[10] += 1
            if do_trade and not scheduled:
                statistics[11] += 1
            target_weights = w[t].copy()
            if pairing == 0:
                target_weights = original[t].copy()
            elif scheduled and t >= start + 169 and pairing > 1:
                target_weights = adjusted(
                    original[t], w[t], old, frame[:, 0], limit, sizes[t], pairing, totals_pair
                )
            required = assigned(
                frame,
                old,
                limit,
                target_weights,
                step,
                minimum,
                notional,
                threshold,
                goal,
                do_trade,
                scheduled,
                gross,
            )
            if capture:
                detail[t, :, 7] = goal
            required = early_exit(
                old, goal, end - t, accel, pace, conditional, window, liquid[t], step, minimum, protected
            )
            if policy > 0:
                required = guard_inventory(
                    old, goal, shock[t], frame[:, 0], step, minimum, limit, policy, maximum, changes
                )
            if required:
                duration = min(15, (end - t) * 60 - 42 - lag)
                assert duration > 0
                cut = minute[t, :, lag : lag + duration]
                filled, avg, offset, _, blocked = match_volume(
                    prior,
                    goal,
                    step,
                    minimum,
                    notional,
                    limit,
                    0.25,
                    fraction,
                    cut[:, :, 0],
                    cut[:, :, 1:3],
                    cut[:, :, 3:5],
                )
                for j in range(20):
                    if abs(filled[j] - prior[j]) < step[j] * 1.0e-7:
                        filled[j] = prior[j]
                    if abs(goal[j] - prior[j]) <= step[j] * 1.0e-7:
                        continue
                    if abs(goal[j] - filled[j]) > step[j] * 1.0e-6:
                        statistics[4 if offset[j] >= 0 else 5] += 1
                        statistics[6] += abs(goal[j] - filled[j]) * frame[j, 0]
                        if blocked[j]:
                            statistics[12] += 1
            else:
                filled = goal.copy()
            if capture:
                detail[t, :, 0] = goal
                detail[t, :, 1] = filled
                detail[t, :, 8] = protected
                detail[t, :, 9] = old
                detail[t, :, 10] = opposite_capacity(liquid[t], old)
                detail[t, :, 11] = capital
            held = np.zeros(20)
            for j in range(20):
                q = filled[j]
                op = frame[j, 0]
                close = frame[j, 1]
                vol = frame[j, 3]
                tick = frame[j, 4]
                funding = old[j] * frame[j, 2]
                pre = old[j] * (op - frame[j, 6]) + reserve[j] - funding
                delta = q - old[j]
                trade = abs(delta * op)
                fee = 0.0
                if trade > 1.0e-7:
                    if frame[j, 5] > 0:
                        assert required and avg[j] > 0.0
                        fee = charge(delta, op, avg[j], vol, slip, commission)
                    else:
                        fee = allowance(trade, op, vol, tick, slip, commission, spread) + trade * 0.002
                    statistics[0] += trade
                    statistics[1] += fee
                    statistics[3] += 1.0
                    if old[j] * q <= 0:
                        statistics[15] += abs(old[j]) * op
                        statistics[16] += abs(q) * op
                    elif abs(q) > abs(old[j]):
                        statistics[13] += trade
                        statistics[17] += 1.0
                    else:
                        statistics[14] += trade
                        statistics[17] += 1.0
                held[j] = abs(q) * close
                if end_month and q != 0.0:
                    price = scheduled_price(exit_tape[month, j], -q, step[j], fraction)
                    if price <= 0.0:
                        return 1, t, j, pnl, exposure, portfolio, statistics, detail
                    reserve[j] = charge(-q, close, price, vol, slip, commission)
                    statistics[0] += held[j]
                    statistics[1] += reserve[j]
                    statistics[3] += 1.0
                    statistics[15] += held[j]
                else:
                    reserve[j] = allowance(held[j], close, vol, tick, slip, commission, spread)
                statistics[2] += funding
                net[j] = pre + q * (close - op) - fee - reserve[j]
                portfolio[month, j] += net[j]
                if capture:
                    detail[t, j, 0] = goal[j]
                    detail[t, j, 1] = q
                    detail[t, j, 2] = fee
                    detail[t, j, 3] = funding
                    detail[t, j, 4] = reserve[j]
                    detail[t, j, 5] = net[j]
                    detail[t, j, 6] = op
            pnl[t] = reduce20(net)
            capital += pnl[t]
            if capital <= 0.0:
                return 2, t, -1, pnl, exposure, portfolio, statistics, detail
            exposure[t] = reduce20(held)
            statistics[7] = max(statistics[7], exposure[t] / capital)
            if exposure[t] > capital + 1.0e-6:
                statistics[8] += 1
            statistics[9] += pnl[t]
            old = filled
    assert abs(statistics[9] - (capital - initial)) < 1.0e-6
    return 0, -1, -1, pnl, exposure, portfolio, statistics, detail
