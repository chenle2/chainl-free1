from __future__ import annotations

import numpy as np
from numba import njit

from .continuous_cash import loss_fraction
from .partial_account import (
    ASSET,
    BOUGHT,
    PAID,
    REMAINING,
    REQUESTED,
    attempt,
    check_value,
    gross_used,
    inventory,
    reduction,
    risk,
)


@njit(cache=True)
def eligible_retry(bars, minute, side, ratio, entry, gate):
    assert 15 <= minute < 60 and (side == -1 or side == 1) and 0 <= gate <= 6
    if not gate:
        return True
    if gate == 3:
        return ratio >= 0.25
    price = bars[minute - 1, 0]
    improved = 0 < price < np.inf and 0 < entry < np.inf and side * (price - entry) <= 0
    if gate == 6:
        return improved
    buy = 0.0
    sell = 0.0
    for k in range(minute - 15, minute):
        sell += bars[k, 3]
        buy += bars[k, 4]
    if not 0 < buy + sell < np.inf:
        return False
    aligned = (buy - sell) * side
    if gate == 2:
        return aligned > 0
    if gate == 4:
        return aligned < 0 and ratio >= 0.25
    if gate == 5:
        return aligned < 0 and improved
    return aligned < 0


@njit(cache=True)
def restricted(tickets, allow, base, prices, minute, gate, tracker):
    allowed = allow.copy()
    for slot in range(2):
        value = int(tickets[slot, ASSET])
        if not value or tickets[slot, REMAINING] <= 0:
            continue
        j = abs(value) - 1
        sign = 1 if value > 0 else -1
        approved = eligible_retry(prices[:, j, :], minute, sign, base[slot, 0], base[slot, 1], gate)
        tracker[0] += 1
        if not approved:
            allowed[j] = 0
            tracker[1] += 1
    return allowed


@njit(cache=True)
def reduce_before_entry(
    book,
    ledger,
    stamp,
    minute,
    delay,
    selected,
    market,
    tape,
    marks,
    lots,
    params,
    cash,
    locked,
    closing,
    audit,
    count,
):
    blocked0 = -1
    blocked1 = -1
    for k in range(2):
        j = book.names[k]
        if j < 0:
            continue
        tick = market[j, 4]
        status, slack = risk(ledger, book, k, marks[j, 3], marks[j, 2], marks[j, 1], tick, params)
        if status:
            return status, cash, count, blocked0, blocked1
        target = (1 if book.qty[k] > 0 else -1) * (j + 1)
        removed = minute == delay and selected[0] != target and selected[1] != target
        if not book.reason[k] and (closing or locked or removed):
            book.reason[k] = 3 if closing else 4 if locked else 1
            book.due[k] = stamp
        if not book.reason[k] or stamp < book.due[k]:
            continue
        cash, count, done = reduction(
            book, k, ledger, stamp, tape[j], tick, lots[0, j], cash, slack, params, audit, count
        )
        if done:
            if not k:
                blocked0 = j
            else:
                blocked1 = j
    return int(cash <= 0), cash, count, blocked0, blocked1


@njit(cache=True)
def close_day(day, book, wallet, opening, equity, opening_equity):
    day[1] = wallet
    day[13] = wallet - opening
    day[18] = equity
    day[19] = equity - opening_equity
    day[20] = gross_used(book)
    day[22] = int(book.qty[0] != 0.0) + int(book.qty[1] != 0.0)
    assert abs(day[13] - day[2] + day[3] + day[4]) < 1e-6
    assert abs(day[19] - day[13] - (equity - wallet) + (opening_equity - opening)) < 1e-6


@njit(cache=True)
def run_session(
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
):
    assert len(permission) == len(days) == len(calendar) == len(decisions) and days.shape[1] == 28
    assert calendar.shape[1] == 8 and decisions.shape[1] == 2
    wallet, opening, locked, peak, largest, equity, prior, count = state
    book = inventory()
    tickets = np.zeros((2, 9))
    initial_fill = np.zeros((2, 2))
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
        params[2] = plan[4]
        params[3] = plan[5]
        params[5] = plan[6]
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
        initial_fill[:] = 0.0
        start = 0
        if not book.qty[0] and not book.qty[1]:
            start = delay if planned and not locked else 60
        for minute in range(start, 60):
            stamp = clock[h] + minute * 60
            if hour == 23 and minute == 50 and not boundary:
                boundary = bool(
                    locked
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
            if delay <= minute <= delay + grace and not locked and not closing and permission[local]:
                if wallet - opening <= -loss or (
                    wallet - opening >= params[5] and wallet - prior >= params[5]
                ):
                    if minute == delay:
                        locked = 1.0
                    tickets[:, ASSET] = 0.0
                else:
                    eligible = allows[h]
                    if minute > delay and gate:
                        eligible = restricted(
                            tickets, eligible, initial_fill, tape[h], minute, gate, decisions[local]
                        )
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
                    if minute == delay and gate:
                        for slot in range(2):
                            if tickets[slot, BOUGHT] > 0:
                                initial_fill[slot, 0] = tickets[slot, BOUGHT] / tickets[slot, REQUESTED]
                                initial_fill[slot, 1] = tickets[slot, PAID] / tickets[slot, BOUGHT]
            error, equity = check_value(book, market, mark, h, minute, stamp, params, activity, wallet)
            if error:
                return error, h, minute
            peak = max(peak, equity)
            largest = max(largest, 1 - equity / peak)
            activity[9] = max(activity[9], prior - equity)
            high = equity - opening >= params[5] and equity - prior >= params[5]
            if not locked and (high or equity - prior <= -loss):
                locked = 1.0
                activity[12] = 1 if high else -1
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
