from __future__ import annotations

import math

import numpy as np
from numba import njit

from .conditional_fills import close_day, reduce_before_entry
from .continuous_cash import loss_fraction
from .partial_account import (
    BOUGHT,
    BUDGET,
    PAID,
    REFERENCE,
    REMAINING,
    REQUESTED,
    add_position,
    check_value,
    gross_used,
    inventory,
    reserve,
)


@njit(cache=True)
def track_closed(recent, book, k, j, side, reason, stamp, closing, locked):
    if j < 0 or book.names[k] >= 0:
        return
    recent[j, 0] = stamp + 60
    recent[j, 1] = side
    recent[j, 2] = reason if reason else 3 if closing else 4 if locked else 1


@njit(cache=True)
def eligible(memory, at, side, rule, hours, offset, price, previous):
    if rule == 0:
        return False
    if rule == 8:
        return True
    last = memory[0]
    if last <= 0 or at < last or at - last >= hours * 3600:
        return False
    same = memory[1] == side
    if rule == 4:
        return not same and memory[2] == 2
    if rule == 5:
        return same and memory[2] == 1
    if not same or memory[2] != 2:
        return False
    if rule == 6:
        return (int(last) - 1 + offset) // 86400 == (at + offset) // 86400
    if rule == 9:
        return 0 < previous < np.inf and 0 < price < np.inf and (price - previous) * side < 0
    return True


@njit(cache=True)
def loss_room(book, markers, loss, opening, wallet, prior, equity, protect_other):
    room = loss + min(0.0, wallet - opening, wallet - prior, equity - prior)
    if protect_other:
        for k in range(2):
            j = book.names[k]
            if j < 0:
                continue
            last = markers[j, 3]
            if not 0 < last < np.inf:
                return 0.0
            room -= max(0.0, book.qty[k] * (last - book.protect[k]))
    return max(0.0, room)


@njit(cache=True)
def reduce_ticket(order, room, tick, step, config, rule):
    ref = order[REFERENCE]
    assert ref > 0 and tick > 0 and step > 0 and room >= 0
    distance = config[6]
    unit = (
        distance + (2 + distance) * config[10] + (1 + distance) * (config[11] + max(0.0002, tick / (2 * ref)))
    )
    target = room / unit
    if rule == 2:
        target = 0.0
    if rule == 3:
        target = 0.5 * order[BUDGET]
    prior = order[REQUESTED]
    amount = min(target, order[BUDGET])
    qty = min(prior, math.floor(amount / (ref * (1 + config[13]) * step) + 1e-9) * step)
    order[REQUESTED] = qty
    order[REMAINING] = qty
    order[BUDGET] = amount
    return unit


@njit(cache=True)
def reopen(
    book,
    h,
    minute,
    stamp,
    selected,
    allows,
    mark,
    tape,
    market,
    regular,
    activity,
    params,
    one,
    two,
    opening,
    wallet,
    count,
    audit,
    recent,
    rule,
    period,
    decisions,
    loss,
    equity,
    prior,
    events,
    serial,
):
    weight = 0
    for v in selected:
        if v and allows[abs(v) - 1] > 0:
            weight += 1
    ticket = np.zeros(9)
    for desired in selected:
        j = abs(desired) - 1
        if not desired or not allows[j] or j == one or j == two:
            continue
        if book.names[0] == j or book.names[1] == j or (book.names[0] >= 0 and book.names[1] >= 0):
            continue
        step = regular[0, j]
        tick = market[h, j, 4]
        ref = tape[h, minute - 1, j, 0]
        ticket[:] = 0.0
        reserve(ticket, desired, weight, wallet, opening, gross_used(book), ref, tick, step, params)
        if not ticket[0]:
            continue
        asked = ticket[REQUESTED]
        previous = tape[h - 1, minute - 1, j, 0] if h > 0 else np.nan
        side = 1 if desired > 0 else -1
        guard = eligible(recent[j], stamp, side, rule, period, int(params[14]), ref, previous)
        cost = 0.0
        room = 0.0
        if guard:
            room = loss_room(book, mark[h, minute - 1], loss, opening, wallet, prior, equity, rule == 7)
            cost = reduce_ticket(ticket, room, tick, step, params, rule)
        balance = wallet
        prior_caps = activity[26]
        if not guard or ticket[REQUESTED] > 0:
            wallet, count = add_position(
                ticket,
                book,
                activity,
                stamp,
                0,
                1 if guard else 0,
                tape[h, minute, j],
                mark[h, minute - 1, j, 3],
                regular,
                tick,
                wallet,
                opening,
                params,
                audit,
                count,
            )
        if guard:
            reduced = ticket[REQUESTED] + step * 1e-7 < asked or activity[26] > prior_caps
            decisions[0] += 1
            decisions[1] += int(reduced)
            decisions[2] += int(reduced and ticket[BOUGHT] > 0)
            decisions[3] += int(reduced and ticket[BOUGHT] == 0)
            if len(events):
                assert serial < len(events)
                events[serial, 0] = stamp
                events[serial, 1] = j
                events[serial, 2] = side
                events[serial, 3] = recent[j, 0]
                events[serial, 4] = recent[j, 1]
                events[serial, 5] = recent[j, 2]
                events[serial, 6] = asked
                events[serial, 7] = ticket[REQUESTED]
                events[serial, 8] = ticket[BOUGHT]
                events[serial, 9] = ticket[PAID]
                events[serial, 10] = ref
                events[serial, 11] = balance
                events[serial, 12] = opening
                events[serial, 13] = equity
                events[serial, 14] = prior
                events[serial, 15] = loss
                events[serial, 16] = room
                events[serial, 17] = cost
                serial += 1
            recent[j, :] = 0.0
    return wallet, count, serial


@njit(cache=True)
def budget_session(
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
    hold,
    rule,
    period,
    audit,
    decisions,
    events,
    serial,
):
    assert len(permission) == len(days) == len(decisions) and days.shape[1] == 28
    assert decisions.shape[1] == 4 and 0 <= rule <= 9
    wallet, opening, locked, peak, largest, equity, prior, count = state
    book = inventory()
    recent = np.zeros((market.shape[1], 3))
    params = parameters.copy()
    month = 0
    for h in range(begin, end):
        while h >= ranges[month, 1]:
            month += 1
            recent[:] = 0.0
        regular = lots[month]
        local = (clock[h] + int(params[14])) // 86400 - first_day
        hour = (clock[h] + int(params[14])) // 3600 % 24
        activity = days[local]
        delay = int(params[8])
        assert delay in (15, 18) and 0 <= hold <= 3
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
                return 2, h, 0, serial
            wallet -= charge
            book.cost[k] += charge
            activity[4] += charge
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
            left_side = 1 if book.qty[0] > 0 else -1
            right_side = 1 if book.qty[1] > 0 else -1
            left_reason = book.reason[0]
            right_reason = book.reason[1]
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
                return error, h, minute, serial
            if one >= 0:
                track_closed(recent, book, 0, one, left_side, left_reason, stamp, closing, locked)
            if two >= 0:
                track_closed(recent, book, 1, two, right_side, right_reason, stamp, closing, locked)
            if minute == delay and not locked and not closing and permission[local]:
                if wallet - opening <= -loss or (
                    wallet - opening >= params[5] and wallet - prior >= params[5]
                ):
                    locked = 1.0
                else:
                    wallet, count, serial = reopen(
                        book,
                        h,
                        minute,
                        stamp,
                        selected[h],
                        allows[h],
                        mark,
                        tape,
                        market,
                        regular,
                        activity,
                        params,
                        one,
                        two,
                        opening,
                        wallet,
                        count,
                        audit,
                        recent,
                        rule,
                        period,
                        decisions[local],
                        loss,
                        equity,
                        prior,
                        events,
                        serial,
                    )
            error, equity = check_value(book, market, mark, h, minute, stamp, params, activity, wallet)
            if error:
                return error, h, minute, serial
            peak = max(peak, equity)
            largest = max(largest, 1 - equity / peak)
            activity[9] = max(activity[9], prior - equity)
            high = equity - opening >= params[5] and equity - prior >= params[5]
            if not locked and (high or equity - prior <= -loss):
                locked = 1.0
                activity[12] = 1 if high else -1
            if not book.qty[0] and not book.qty[1] and (not planned or locked or minute >= delay):
                break
        must_close = boundary or (hour == 23 and (locked or book.reason[0] or book.reason[1]))
        if must_close and (book.qty[0] or book.qty[1]):
            return 3, h, 59, serial
        if hour == 23:
            close_day(activity, book, wallet, opening, equity, prior)
    assert not np.any(book.qty)
    state[:] = np.array([wallet, opening, locked, peak, largest, equity, prior, float(count)])
    return 0, -1, -1, serial
