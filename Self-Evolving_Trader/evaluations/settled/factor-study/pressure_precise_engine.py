from __future__ import annotations
import math
import numpy as np
from numba import njit
from sim.volume_allocation import match_volume

from pressure_engine import reduce20, assigned, charge, allowance, scheduled_price, FailedFill


@njit(cache=True)
def early_exit(frame, old, goal, remaining, early, method, limit, liquid, step, minimum, protected):
    change = False
    for j in range(20):
        cur = old[j]
        goal_now = goal[j]
        if remaining <= 168 and method > 0:
            depth = liquid[j]
            old_ok = abs(cur) <= depth[int(cur < 0.0)] * remaining / early
            new_ok = abs(goal_now) <= depth[int(goal_now < 0.0)] * remaining / early
            if not old_ok or not new_ok:
                protected[j] = True
        triggered = protected[j] or remaining <= 6
        if method < 0:
            triggered = remaining <= early
        if triggered:
            speed = early if method > 0 and protected[j] else 1
            lots = round(abs(cur) / step[j])
            units = max(0, math.floor(lots * (remaining - speed) / remaining))
            keep = units * step[j]
            if keep < minimum[j] or cur * goal_now <= 0.0:
                keep = 0.0
            goal[j] = math.copysign(min(abs(goal_now), keep), cur)
        change |= abs(goal[j] - cur) > step[j] * 1.0e-7
    return change


@njit(cache=True)
def on_profit(
    prices,
    quote,
    step,
    minimum,
    tape,
    charge_start,
    mode,
    target,
    retreat,
    portion,
    fraction,
    cash,
    slip,
    commission,
    spread,
    lag,
    waiting,
    reserves,
    net,
    held,
    totals,
    contribution,
    trace,
    minimum_profit,
):
    watch = lag + 14 if waiting else 1
    maximum = 0.0
    level = target * cash
    result = np.empty(20)
    extra = 0.0
    triggered = -1
    for k in range(watch, 60):
        amount = 0.0
        for j in range(20):
            amount += charge_start[j] + tape[j] * (prices[k, j, 0] - quote[j, 0])
        if amount < level and maximum < level:
            continue
        accrued = 0.0
        for j in range(20):
            price = prices[k, j, 0]
            marked = abs(tape[j]) * price
            debit = allowance(marked, price, quote[j, 3], quote[j, 4], slip, commission, spread)
            result[j] = charge_start[j] + tape[j] * (price - quote[j, 0]) - debit
            accrued += result[j]
        maximum = max(maximum, accrued)
        if maximum < level:
            continue
        if retreat > 0.0 and (maximum - accrued) < retreat * (maximum + cash):
            continue
        triggered = k
        extra = accrued
        break
    if triggered < 0:
        return
    trace[0] = triggered + 1
    trace[1] = maximum
    trace[2] = extra
    trace[3] = cash
    trace[4] = triggered + 1 + lag
    begin = triggered + 1 + lag
    if begin >= 60:
        return
    top = -1
    best = 0.0
    for j in range(20):
        if result[j] > best and tape[j] != 0.0:
            top = j
            best = result[j]
    for j in range(20):
        current = tape[j]
        if current == 0.0:
            continue
        if mode == 1 and result[j] <= minimum_profit:
            continue
        if mode == 3 and j != top:
            continue
        lots = round(abs(current) / step[j])
        chosen = math.floor(lots * portion + 1.0e-9)
        if chosen * step[j] < minimum[j] - step[j] * 1.0e-6:
            continue
        if (lots - chosen) * step[j] < minimum[j] - step[j] * 1.0e-6:
            chosen = lots
        side = int(current < 0.0)
        pending = chosen
        price = prices[triggered, j, 0]
        trace[5] += pending * step[j] * price
        spent = 0.0
        for minute in range(begin, min(begin + 15, 60)):
            available = prices[minute, j, 1 + side]
            execution = prices[minute, j, 3 + side]
            if available <= 0.0:
                continue
            units = min(pending, math.floor(available * fraction / step[j] + 1.0e-9))
            if units * step[j] < minimum[j] - step[j] * 1.0e-6:
                continue
            spent += units * step[j] * execution / available
            trace[6] += 1.0
            pending -= units
            if pending <= 0:
                break
        if pending == chosen:
            totals[5] += 1.0
            totals[6] += chosen * step[j] * price
            continue
        if pending:
            totals[4] += 1.0
            totals[6] += pending * step[j] * price
        delta = -math.copysign((chosen - pending) * step[j], current)
        average = spent / abs(delta)
        fees = charge(delta, price, average, quote[j, 3], slip, commission)
        amount = abs(delta) * price
        new = math.copysign((lots - chosen + pending) * step[j], current)
        assert abs(new) <= abs(current) + 1.0e-8 and new * current >= 0.0
        close = quote[j, 1]
        planned = allowance(abs(new) * close, close, quote[j, 3], quote[j, 4], slip, commission, spread)
        effect = delta * (close - price) - fees + reserves[j] - planned
        trace[7] += amount
        trace[8] += fees
        trace[9] += effect
        trace[10] += delta * (close - price)
        trace[11] += reserves[j] - planned
        trace[12] += 1.0
        totals[0] += amount
        totals[1] += fees
        totals[3] += 1.0
        totals[15 if new == 0.0 else 14] += amount
        if new != 0.0:
            totals[17] += 1.0
        tape[j] = new
        reserves[j] = planned
        net[j] += effect
        held[j] = abs(new) * close
        contribution[j] += effect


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
    method,
    early,
    liquid,
    observations,
    action,
    target,
    retreat,
    portion,
    log,
    allowed,
    minimum_profit,
):
    capital, unit, reinvest, commission, slip, spread, fraction, threshold = settings
    initial = capital
    n = hour.shape[0]
    pnl = np.zeros(n)
    exposure = np.zeros(n)
    portfolio = np.zeros((12, 20))
    statistics = np.zeros(18)
    detail = np.zeros((n if capture else 0, 20, 7))
    totals = np.empty(20)
    charges = np.empty(20)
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
                charges[j] = pre - fee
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
            if action and allowed[t] and end - t > 6:
                on_profit(
                    observations[t],
                    frame,
                    step,
                    minimum,
                    filled,
                    charges,
                    action,
                    target,
                    retreat,
                    portion,
                    fraction,
                    capital,
                    slip,
                    commission,
                    spread,
                    lag,
                    required,
                    reserve,
                    net,
                    held,
                    statistics,
                    portfolio[month],
                    log[t],
                    minimum_profit,
                )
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


def run_year(
    data,
    weights,
    active,
    lag,
    settings,
    details,
    method,
    early,
    liquid,
    observations,
    policy,
    allowed,
    minimum_profit,
):
    assert minimum_profit >= 0 and np.isfinite(minimum_profit)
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
    log = np.zeros((len(active), 13))
    action, target, retreat, portion = policy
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
        observations,
        int(action),
        float(target),
        float(retreat),
        float(portion),
        log,
        allowed,
        float(minimum_profit),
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
    return stats, net, annual, log
