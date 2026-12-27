from __future__ import annotations
import math
import numpy as np
from numba import njit
from sim.volume_allocation import match_volume

from pressure_engine import reduce20, assigned, charge, allowance, scheduled_price, FailedFill


@njit(cache=True)
def early_exit(frame, old, goal, remaining, early, method, limit, liquid, step, minimum, protected):
    action = False
    timed = early > 0 and remaining <= early
    for j in range(20):
        cap = liquid[j] * 0.01
        if method == 12:
            cap = min(cap, limit * 0.2)
        if timed and method == 8:
            if max(abs(old[j]), abs(goal[j])) * frame[j, 6] > cap:
                protected[j] = True
        if timed and (method != 8 or protected[j]):
            number = round(abs(old[j]) / step[j])
            keep = 0.0 if method <= 4 else math.floor(number * (remaining - 1) / remaining)
            if keep * step[j] < minimum[j]:
                keep = 0.0
            value = math.copysign(keep * step[j], old[j])
            if value * goal[j] > 0 and abs(goal[j]) < abs(value):
                value = goal[j]
            if value * goal[j] <= 0:
                value = 0.0
            goal[j] = value
        if method in (9, 10, 11, 12):
            if method == 9 and remaining > 24:
                action |= abs(goal[j] - old[j]) > step[j] * 1.0e-7
                continue
            if abs(goal[j]) * frame[j, 6] > cap:
                possible = math.floor(cap / (step[j] * frame[j, 6]) + 1.0e-9)
                qty = possible * step[j]
                if qty < minimum[j]:
                    qty = 0.0
                goal[j] = math.copysign(qty, goal[j])
        action |= abs(goal[j] - old[j]) > step[j] * 1.0e-7
    return action


@njit(cache=True)
def simulate(hour, minute, exit_tape, lot, span, w, active, lag, settings, capture, method, early, liquid):
    capital, unit, reinvest, commission, slip, spread, fraction, threshold = settings
    initial = capital
    n = hour.shape[0]
    pnl = np.zeros(n)
    exposure = np.zeros(n)
    portfolio = np.zeros((12, 20))
    statistics = np.zeros(18)
    detail = np.zeros((n if capture else 0, 20, 7))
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
            required = assigned(
                frame, old, limit, w[t], step, minimum, notional, threshold, goal, do_trade, scheduled, gross
            )
            if method != 0:
                required = early_exit(
                    frame, old, goal, end - t, early, method, limit, liquid[t], step, minimum, protected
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


def run_year(data, weights, active, lag, settings, details, method, early, liquid):
    assert (
        lag in (0, 60, 180, 600)
        and weights.shape == (len(data.clock), 20)
        and active.shape == (len(data.clock),)
    )
    assert active.dtype == np.bool_ and weights.dtype == np.float64 and len(settings) == 8
    assert data.hour.shape == (len(data.clock), 20, 7) and data.minute.shape == (len(data.clock), 20, 25, 5)
    assert (
        data.exit.shape == (12, 20, 42, 2, 2)
        and data.lot.shape == (12, 3, 20)
        and data.spans.shape == (12, 2)
    )
    assert (
        np.isfinite(weights).all()
        and abs(weights).max() <= 0.250001
        and abs(weights).sum(1).max() <= 1.000001
    )
    settings = np.asarray(settings, dtype=np.float64)
    code, t, j, net, exposure, coins, statistics, detail = simulate(
        data.hour,
        data.minute,
        data.exit,
        data.lot,
        data.spans,
        np.ascontiguousarray(weights),
        np.ascontiguousarray(active),
        lag // 60,
        settings,
        details,
        method,
        early,
        liquid,
    )
    if code:
        description = "月末退出不足" if code == 1 else "可平仓净值耗尽"
        raise FailedFill(f"{description} {data.clock[t]} {data.symbols[t, j] if j >= 0 else ''}")
    assert np.isfinite(net).all()
    assert abs(net.sum() - coins.sum()) < 1.0e-5 and abs(statistics[0] - statistics[13:17].sum()) < 1.0e-4
    nav = settings[0] + np.r_[0.0, net.cumsum()]
    dd = 100.0 * max(1.0 - nav / np.maximum.accumulate(nav))
    annual = {}
    for b, (left, right) in enumerate(data.spans):
        for k, symbol in enumerate(data.symbols[left]):
            annual[symbol] = annual.get(symbol, 0.0) + coins[b, k]
    stats = [
        len(net),
        net.sum(),
        net.mean(),
        dd,
        net.min(),
        net.reshape(-1, 24).sum(1).min(),
        statistics[0],
        statistics[1],
        statistics[2],
        exposure.mean(),
        int(statistics[3]),
        int(statistics[4]),
        int(statistics[5]),
        statistics[6],
        statistics[7],
        int(statistics[8]),
        statistics[13],
        statistics[14],
        statistics[16],
        statistics[15],
        int(statistics[17]),
        net.sum() + statistics[1] + statistics[2],
    ]
    return stats, net, annual, detail
