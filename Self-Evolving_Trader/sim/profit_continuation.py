from __future__ import annotations

import numpy as np
from numba import njit

from .conditional_fills import close_day, reduce_before_entry
from .continuous_cash import loss_fraction
from .feedback import require
from .partial_account import ASSET, attempt, check_value, gross_used, inventory


@njit(cache=True)
def support(book, tape, marks, h, m, period):
    assert 1 <= period < 60
    change = 0.0
    flow = 0.0
    for slot in range(2):
        j = book.names[slot]
        if j < 0:
            continue
        start = h * 60 + m - period
        if start < 0:
            return np.nan, np.nan
        q = book.qty[slot]
        a = marks[start // 60, start % 60, j, 3]
        b = marks[h, m, j, 3]
        if not 0 < a < np.inf or not 0 < b < np.inf:
            return np.nan, np.nan
        buy = 0.0
        sell = 0.0
        for t in range(start + 1, start + period + 1):
            sell += tape[t // 60, t % 60, j, 3]
            buy += tape[t // 60, t % 60, j, 4]
        if not 0 < buy + sell < np.inf:
            return np.nan, np.nan
        change += q * (b - a)
        flow += q * b * (buy - sell) / (buy + sell)
    return change, flow


@njit(cache=True)
def extend(mode, change, flow):
    if mode == 1:
        return False
    if mode == 2:
        return True
    if mode == 3:
        return change > 0
    if mode == 4:
        return change > 0 and flow > 0
    if mode == 5:
        return flow > 0
    if mode == 6:
        return change < 0 and flow < 0
    raise ValueError("离场条件未登记")


@njit(cache=True)
def profit_session(
    clock,
    ranges,
    lots,
    market,
    tape,
    mark,
    selected,
    allows,
    parameters,
    begin,
    end,
    state,
    first_day,
    days,
    permission,
    calendar,
    audit,
    decisions,
    config,
    window,
):
    assert len(permission) == len(days) == len(calendar) == len(decisions) and days.shape[1] == 28
    assert calendar.shape[1] == 8 and decisions.shape[1] == 9
    wallet, opening, locked, peak, largest, equity, prior, count = state
    book = inventory()
    tickets = np.zeros((2, 9))
    mode, trigger, cap, room, minimum = config
    params = parameters.copy()
    month = 0
    for h in range(begin, end):
        while h >= ranges[month, 1]:
            month += 1
        regular = lots[month]
        local = (clock[h] + int(params[14])) // 86400 - first_day
        hour = (clock[h] + int(params[14])) // 3600 % 24
        activity = days[local]
        plan = calendar[local]
        hold = int(plan[0])
        grace = int(plan[1])
        kind = int(plan[2])
        gate = int(plan[3])
        trace = decisions[local]
        assert not grace and not gate and not kind
        params[2] = plan[4]
        params[3] = plan[5]
        params[5] = trigger if mode else plan[6]
        params[7] = plan[7]
        delay = int(params[8])
        assert 0 <= hold <= 3 and 0 <= kind <= 2 and 0 <= gate <= 6
        assert 15 <= delay <= delay + grace < 50 and (not gate or kind == 1)
        assert 0 < params[2] <= params[1] and 0 <= params[3] <= 1 and params[5] > 0 and 0 < params[7] <= 0.05
        if not hour:
            opening = wallet
            prior = equity
            locked = 0.0
            activity[0] = opening
            activity[17] = prior
            activity[21] = gross_used(book)
            assert permission[local] or not np.any(book.qty)
        loss = loss_fraction(opening, params[0], params[3], params[7], 4.0, 1) * opening
        boundary = h + 1 == ranges[month, 1] or (
            hour == 23 and (not hold or local + 1 == len(days) or not permission[local + 1])
        )
        planned = bool(permission[local] and (selected[h, 0] or selected[h, 1]))
        for k in range(2):
            j = book.names[k]
            if j < 0:
                continue
            charge = book.qty[k] * market[h, j, 2]
            if not np.isfinite(charge):
                return 2, h, 0
            wallet -= charge
            book.cost[k] += charge
            activity[4] += charge
        tickets[:] = 0.0
        start = 0
        if not book.qty[0] and not book.qty[1]:
            start = delay if planned and not locked and not trace[2] else 60
        for minute in range(start, 60):
            stamp = clock[h] + minute * 60
            if hour == 23 and minute == 50 and not boundary:
                boundary = bool(
                    locked
                    or trace[2] > 0
                    or book.reason[0]
                    or book.reason[1]
                    or (hold == 2 and equity <= wallet)
                    or (hold == 3 and equity >= wallet)
                )
            closing = boundary and minute >= 50
            error, wallet, count, one, two = reduce_before_entry(
                book,
                activity,
                stamp,
                minute,
                delay,
                selected[h],
                market[h],
                tape[h, minute],
                mark[h, minute],
                regular,
                params,
                wallet,
                locked,
                closing,
                audit,
                count,
            )
            if error:
                return error, h, minute
            if minute == delay and not locked and not closing and permission[local] and not trace[2]:
                if wallet - opening <= -loss or (
                    wallet - opening >= params[5] and wallet - prior >= params[5]
                ):
                    locked = 1.0
                    tickets[:, ASSET] = 0.0
                else:
                    eligible = allows[h]
                    wallet, count = attempt(
                        book,
                        tickets,
                        h,
                        minute,
                        stamp,
                        selected[h],
                        eligible,
                        mark,
                        tape,
                        regular,
                        market,
                        activity,
                        params,
                        one,
                        two,
                        kind,
                        opening,
                        wallet,
                        count,
                        audit,
                    )
            error, equity = check_value(book, market, mark, h, minute, stamp, params, activity, wallet)
            if error:
                return error, h, minute
            peak = max(peak, equity)
            largest = max(largest, 1 - equity / peak)
            activity[9] = max(activity[9], prior - equity)
            available = equity - max(opening, prior)
            trace[0] = max(trace[0], available)
            if not trace[1] and available >= 10:
                trace[1] = stamp + 60
            high = equity - opening >= params[5] and equity - prior >= params[5]
            if not locked and equity - prior <= -loss:
                locked = 1.0
                activity[12] = -1
            if not locked and not mode and high:
                locked = 1.0
                activity[12] = 1
            if not locked and mode and (high or trace[2] > 0):
                if not trace[2]:
                    trace[2] = stamp + 60
                    change, flow = support(book, tape, mark, h, minute, window)
                    trace[3] = available
                    trace[4] = change
                    trace[5] = flow
                    trace[6] = int(extend(int(mode), change, flow) and available < cap)
                if (
                    not trace[6]
                    or available >= cap
                    or available <= max(minimum, trace[0] - room)
                    or (not book.qty[0] and not book.qty[1])
                    or (hour == 23 and minute >= 49)
                ):
                    locked = 1.0
                    activity[12] = 1
                    trace[7] = stamp + 60
                    trace[8] = available
            if not book.qty[0] and not book.qty[1] and (not planned or locked or minute >= delay + grace):
                break
        must_close = boundary or (hour == 23 and (locked or book.reason[0] or book.reason[1]))
        if must_close and (book.qty[0] or book.qty[1]):
            return 3, h, 59
        if hour == 23:
            close_day(activity, book, wallet, opening, equity, prior)
    assert not np.any(book.qty)
    state[:] = np.array([wallet, opening, locked, peak, largest, equity, prior, float(count)])
    return 0, -1, -1


def measure(route, source, config, start, end, log, protection, window):
    n = end - start
    require(0 <= start < end <= len(route.active), "资金回放范围错误")
    state = np.array([config[0], config[0], 0.0, config[0], 0.0, config[0], config[0], 0.0])
    days = np.zeros((n, 28))
    days[:, 11] = np.inf
    fills = np.zeros((n * 144 if log else 0, 16))
    decisions = np.zeros((n, 9))
    origin = (source[0][0][0] + start * 86400 + int(config[14])) // 86400
    total = 0
    for segment in source:
        length = len(segment[0])
        first = max(start * 24 - total, 0)
        last = min(end * 24 - total, length)
        if first < last:
            i = slice(total, total + length)
            code, h, m = profit_session(
                *segment,
                route.orders[i],
                route.permitted[i],
                config,
                first,
                last,
                state,
                origin,
                days,
                route.active[start:end],
                route.calendar[start:end],
                fills,
                decisions,
                protection,
                window,
            )
            if code:
                return code, int(segment[0][h] + m * 60), days, state, fills[fills[:, 0] > 0], decisions
        total += length
        if total >= end * 24:
            break
    require(
        total >= end * 24 and np.all(days[:, 1] > 0) and abs(state[0] - config[0] - days[:, 13].sum()) < 1e-6,
        "全程未结清",
    )
    trades = fills[: int(state[7])]
    if log:
        require(
            len(trades) == int(days[:, 5:7].sum())
            and abs(trades[:, 4].sum() - days[:, 3].sum()) < 1e-6
            and abs(trades[:, 5].sum() - days[:, 2].sum()) < 1e-6,
            "逐笔金额或费用差异",
        )
    return 0, -1, days, state, trades, decisions
