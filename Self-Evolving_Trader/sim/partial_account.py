from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

from .continuous_cash import loss_fraction
from .leveraged_day import capacity, coverage, quote
from .overnight_cash import record_fill


class Book(NamedTuple):
    names: np.ndarray
    qty: np.ndarray
    cost: np.ndarray
    basis: np.ndarray
    protect: np.ndarray
    reason: np.ndarray
    due: np.ndarray


@njit(cache=True)
def inventory():
    return Book(
        np.full(2, -1, dtype=np.int64),
        np.zeros(2),
        np.zeros(2),
        np.zeros(2),
        np.zeros(2),
        np.zeros(2, dtype=np.int64),
        np.zeros(2, dtype=np.int64),
    )


@njit(cache=True)
def gross_used(book):
    return abs(book.qty[0]) * book.basis[0] + abs(book.qty[1]) * book.basis[1]


@njit(cache=True)
def risk(ledger, book, k, mid, low, high, tick, params):
    if not 0 < low <= mid <= high < np.inf:
        return 2, -np.inf
    worst = low if book.qty[k] > 0 else high
    buffer = coverage(
        book.basis[k], book.qty[k], worst, book.cost[k], params[1], params[4], tick, params[10], params[11]
    )
    ledger[11] = min(buffer, ledger[11])
    return int(buffer <= 0), buffer


@njit(cache=True)
def reduction(book, slot, ledger, stamp, candle, tick, step, balance, free, params, audit, count):
    side = 1 if book.qty[slot] > 0 else -1
    px, volume = quote(candle, -side, tick, params[11])
    available = math.floor(volume * params[12] / step + 1e-9) * step
    filled = min(abs(book.qty[slot]), available)
    if not 0 < px < np.inf or filled <= 0:
        return balance, count, False
    if book.reason[slot] == 2:
        px = min(px, book.protect[slot]) if side > 0 else max(px, book.protect[slot])
    gross = filled * side * (px - book.basis[slot])
    charged = px * filled * params[10]
    balance += gross - charged
    if len(audit):
        count = record_fill(
            audit,
            int(count),
            stamp,
            book.names[slot],
            -side * filled,
            px,
            charged,
            gross,
            book.reason[slot],
            balance,
            free,
            book.basis[slot],
        )
    ledger[2] += gross
    ledger[3] += charged
    ledger[6] += 1
    ledger[8] += int(book.reason[slot] == 2)
    book.cost[slot] *= max(0.0, 1 - filled / abs(book.qty[slot]))
    book.qty[slot] -= filled * side
    if abs(book.qty[slot]) < step * 1e-7:
        book.qty[slot] = 0.0
        book.names[slot] = -1
        book.reason[slot] = 0
        book.cost[slot] = 0.0
    return balance, count, True


ASSET, REQUESTED, REMAINING, BUDGET, REFERENCE, LOWER, UPPER, PAID, BOUGHT = range(9)


@njit(cache=True)
def reserve(ticket, value, weight, wallet, opening, used, reference, tick, step, params):
    if not 0 < reference < np.inf or not 0 < tick < np.inf or not 0 < step < np.inf:
        return
    amount = capacity(min(wallet, opening), params[0], params[3]) * params[2]
    budget = max(0.0, min(amount - used, amount / max(1.0, weight)))
    drift = params[13]
    qty = math.floor(budget / (reference * (1 + drift) * step) + 1e-9) * step
    ticket[ASSET] = value
    ticket[REQUESTED] = qty
    ticket[REMAINING] = qty
    ticket[BUDGET] = budget
    ticket[REFERENCE] = reference
    ticket[LOWER] = math.ceil(reference * (1 - drift) / tick - 1e-10) * tick
    ticket[UPPER] = math.floor(reference * (1 + drift) / tick + 1e-10) * tick


@njit(cache=True)
def add_position(
    ticket, book, ledger, stamp, waited, kind, candle, prior, lot, tick, wallet, opening, params, audit, count
):
    j = abs(int(ticket[ASSET])) - 1
    side = 1 if ticket[ASSET] > 0 else -1
    previous = ticket[BOUGHT] > 0
    if previous:
        if book.names[0] == j:
            k = 0
        elif book.names[1] == j:
            k = 1
        else:
            ticket[ASSET] = 0
            return wallet, count
        if book.reason[k] or book.qty[k] * side <= 0:
            ticket[ASSET] = 0
            return wallet, count
    else:
        if book.names[0] == j or book.names[1] == j or (book.names[0] >= 0 and book.names[1] >= 0):
            ticket[ASSET] = 0
            return wallet, count
        k = 0 if book.names[0] < 0 else 1
    px, volume = quote(candle, side, tick, params[11])
    if not 0 < px < np.inf or (px > ticket[UPPER] if side > 0 else px < ticket[LOWER]):
        ledger[14] += 1
        return wallet, count
    step = lot[0, j]
    filled = min(ticket[REMAINING], math.floor(volume * params[12] / step + 1e-9) * step)
    used = gross_used(book)
    cap = capacity(min(wallet, opening), params[0], params[3]) * params[2]
    if kind:
        left = min(ticket[BUDGET] - ticket[PAID], cap - used)
        affordable = max(0.0, math.floor(left / (px * step) + 1e-9) * step)
        if filled > affordable + step * 1e-7:
            ledger[26] += 1
        filled = min(affordable, filled)
    if filled < lot[1, j] or filled * min(px, ticket[REFERENCE]) < lot[2, j] * 1.0002 or filled <= 0:
        ledger[15] += 1
        return wallet, count
    paid = filled * px
    cost = paid * params[10]
    if (used + paid) / params[1] + cost > wallet or used + paid > cap + 1e-6:
        ledger[15] += 1
        return wallet, count
    stop = px * (1 - params[6] * side)
    stop = math.ceil(stop / tick - 1e-9) * tick if side > 0 else math.floor(stop / tick + 1e-9) * tick
    if previous:
        stop = max(stop, book.protect[k]) if side > 0 else min(stop, book.protect[k])
    if not 0 < prior < np.inf or side * (prior - stop) <= 0 or side * (px - stop) <= 0:
        ticket[ASSET] = 0.0
        return wallet, count
    old = abs(book.qty[k]) if previous else 0.0
    quantity = old + filled
    basis = (old * book.basis[k] + paid) / quantity if previous else px
    costs = book.cost[k] + cost if previous else cost
    if coverage(basis, quantity * side, stop, costs, params[1], params[4], tick, params[10], params[11]) <= 0:
        ledger[16] += 1
        ticket[ASSET] = 0.0
        return wallet, count
    book.names[k] = j
    book.qty[k] = side * quantity
    book.cost[k] = costs
    book.basis[k] = basis
    book.protect[k] = stop
    wallet -= cost
    ticket[REMAINING] -= filled
    ticket[PAID] += paid
    ticket[BOUGHT] += filled
    assert ticket[BOUGHT] <= ticket[REQUESTED] + step * 1e-7
    assert not kind or ticket[PAID] <= ticket[BUDGET] + 1e-6
    if len(audit):
        counter = int(count)
        tag = 5 if previous else 6 if waited else 0
        count = record_fill(
            audit, counter, stamp, j, filled * side, px, cost, 0.0, tag, wallet, paid / params[1], basis
        )
        audit[counter, 10] = ticket[BUDGET]
        audit[counter, 11] = ticket[REQUESTED]
        audit[counter, 12] = ticket[BOUGHT]
        audit[counter, 13] = stop
        audit[counter, 14] = ticket[REFERENCE]
        audit[counter, 15] = waited
    ledger[3] += cost
    ledger[5] += int(not previous)
    ledger[7] += paid
    ledger[10] = max(ledger[10], used + paid)
    if waited:
        ledger[23] += 1
        ledger[24] += paid
        ledger[25] += int(not previous)
    if ticket[REMAINING] < step * 1e-7:
        ticket[ASSET] = 0.0
    return wallet, count


@njit(cache=True)
def attempt(
    book,
    tickets,
    h,
    minute,
    stamp,
    weights,
    allows,
    prior,
    tape,
    lot,
    market,
    ledger,
    config,
    blocked0,
    blocked1,
    kind,
    opening,
    wallet,
    count,
    audit,
):
    elapsed = minute - int(config[8])
    weight = 0
    for v in weights:
        if v and allows[abs(v) - 1] > 0:
            weight += 1
    for pos in range(2):
        ticket = tickets[pos]
        value = int(ticket[ASSET]) if elapsed else int(weights[pos])
        j = abs(value) - 1
        if not value or not allows[j]:
            continue
        if j == blocked0 or j == blocked1:
            ticket[ASSET] = 0
            continue
        tick = market[h, j, 4]
        if not elapsed:
            if book.names[0] == j or book.names[1] == j or (book.names[0] >= 0 and book.names[1] >= 0):
                continue
            reserve(
                ticket,
                value,
                weight,
                wallet,
                opening,
                gross_used(book),
                tape[h, minute - 1, j, 0],
                tick,
                lot[0, j],
                config,
            )
        if not ticket[ASSET]:
            continue
        if elapsed:
            if (kind == 1 and not ticket[BOUGHT]) or ticket[REMAINING] <= 0:
                ticket[ASSET] = 0
                continue
            ledger[27] += 1
        wallet, count = add_position(
            ticket,
            book,
            ledger,
            stamp,
            elapsed,
            kind,
            tape[h, minute, j],
            prior[h, minute - 1, j, 3],
            lot,
            tick,
            wallet,
            opening,
            config,
            audit,
            count,
        )
    return wallet, count


@njit(cache=True)
def check_value(book, market, marks, h, m, stamp, params, ledger, cash):
    equity = cash
    for k in range(2):
        j = book.names[k]
        if j < 0:
            continue
        tick = market[h, j, 4]
        low, high, mid = marks[h, m, j, 2], marks[h, m, j, 1], marks[h, m, j, 3]
        status, _ = risk(ledger, book, k, mid, low, high, tick, params)
        if status:
            return status, equity
        side = 1 if book.qty[k] > 0 else -1
        reserve = abs(book.qty[k]) * (mid * (params[10] + params[11]) + max(0.0002 * mid, tick / 2))
        equity += book.qty[k] * (mid - book.basis[k]) - reserve
        adverse = low if side > 0 else high
        if not book.reason[k] and (adverse - book.protect[k]) * side <= 0:
            book.reason[k] = 2
            book.due[k] = stamp + int(params[9]) * 60
    return int(equity <= 0), equity


@njit(cache=True)
def staged(
    clock,
    ranges,
    lots,
    market,
    tape,
    mark,
    selected,
    allows,
    params,
    begin,
    end,
    state,
    first_day,
    days,
    include,
    policy,
    audit,
    grace,
    kind,
):
    initial, _, _, fraction, _, limit, _, loss, delay, _, _, _, _, _, offset = params
    wallet, opening, locked, peak, largest, equity, start_equity, count = state
    assert len(include) == len(days) and days.shape[1] == 28 and (not len(audit) or audit.shape[1] == 16)
    assert 0 <= policy <= 3 and 0 <= kind <= 2 and grace >= 0 and 0 < delay <= delay + grace < 50
    assert kind or not grace
    loss_amount = loss_fraction(opening, initial, fraction, loss, 4.0, 1) * opening
    book = inventory()
    tickets = np.zeros((2, 9))
    month = 0
    for h in range(begin, end):
        while h >= ranges[month, 1]:
            month += 1
        lots_now = lots[month]
        local = (clock[h] + int(offset)) // 86400 - first_day
        hour = (clock[h] + int(offset)) // 3600 % 24
        day = days[local]
        if hour == 0:
            opening = wallet
            start_equity = equity
            locked = 0.0
            loss_amount = loss_fraction(opening, initial, fraction, loss, 4.0, 1) * opening
            day[0] = opening
            day[17] = start_equity
            day[21] = gross_used(book)
            assert include[local] or not np.any(book.qty)
        boundary = h + 1 == ranges[month, 1] or (
            hour == 23 and (not policy or local + 1 == len(days) or not include[local + 1])
        )
        for k in range(2):
            j = book.names[k]
            if j < 0:
                continue
            payment = book.qty[k] * market[h, j, 2]
            if not np.isfinite(payment):
                return 2, h, 0
            wallet -= payment
            book.cost[k] += payment
            day[4] += payment
        tickets[:] = 0.0
        for minute in range(60):
            stamp = clock[h] + 60 * minute
            if hour == 23 and minute == 50 and not boundary:
                boundary = bool(
                    locked
                    or book.reason[0]
                    or book.reason[1]
                    or (policy == 2 and equity <= wallet)
                    or (policy == 3 and equity >= wallet)
                )
            closing = boundary and minute >= 50
            blocked0 = -1
            blocked1 = -1
            for k in range(2):
                j = book.names[k]
                if j < 0:
                    continue
                tick = market[h, j, 4]
                status, slack = risk(
                    day,
                    book,
                    k,
                    mark[h, minute, j, 3],
                    mark[h, minute, j, 2],
                    mark[h, minute, j, 1],
                    tick,
                    params,
                )
                if status:
                    return status, h, minute
                desired = (1 if book.qty[k] > 0 else -1) * (j + 1)
                removed = minute == delay and selected[h, 0] != desired and selected[h, 1] != desired
                if not book.reason[k] and (closing or locked or removed):
                    book.reason[k] = 3 if closing else 4 if locked else 1
                    book.due[k] = stamp
                if not book.reason[k] or stamp < book.due[k]:
                    continue
                wallet, count, traded = reduction(
                    book,
                    k,
                    day,
                    stamp,
                    tape[h, minute, j],
                    tick,
                    lots_now[0, j],
                    wallet,
                    slack,
                    params,
                    audit,
                    count,
                )
                if traded:
                    if k == 0:
                        blocked0 = j
                    else:
                        blocked1 = j
            if wallet <= 0:
                return 1, h, minute
            if delay <= minute <= delay + grace and not locked and not closing and include[local]:
                if wallet - opening <= -loss_amount or (
                    wallet - opening >= limit and wallet - start_equity >= limit
                ):
                    if minute == delay:
                        locked = 1.0
                    tickets[:, ASSET] = 0.0
                else:
                    wallet, count = attempt(
                        book,
                        tickets,
                        h,
                        minute,
                        stamp,
                        selected[h],
                        allows[h],
                        mark,
                        tape,
                        lots_now,
                        market,
                        day,
                        params,
                        blocked0,
                        blocked1,
                        kind,
                        opening,
                        wallet,
                        count,
                        audit,
                    )
            error, equity = check_value(book, market, mark, h, minute, stamp, params, day, wallet)
            if error:
                return error, h, minute
            peak = max(peak, equity)
            largest = max(largest, 1 - equity / peak)
            day[9] = max(day[9], start_equity - equity)
            enough = equity - opening >= limit and equity - start_equity >= limit
            if not locked and (enough or equity - start_equity <= -loss_amount):
                locked = 1.0
                day[12] = 1 if enough else -1
            if closing and not (book.qty[0] or book.qty[1]):
                break
        if (boundary or (hour == 23 and (locked or book.reason[0] or book.reason[1]))) and (
            book.qty[0] or book.qty[1]
        ):
            return 3, h, 59
        if hour == 23:
            day[1] = wallet
            day[13] = wallet - opening
            day[18] = equity
            day[19] = equity - start_equity
            day[20] = gross_used(book)
            day[22] = int(book.qty[0] != 0) + int(book.qty[1] != 0)
            assert abs(day[13] - day[2] + day[3] + day[4]) < 1e-6
            assert abs(day[19] - day[13] - (equity - wallet) + (start_equity - opening)) < 1e-6
    assert not np.any(book.qty)
    state[:] = np.array([wallet, opening, locked, peak, largest, equity, start_equity, float(count)])
    return 0, -1, -1
