from __future__ import annotations

import math
from numba import njit
import numpy as np


@njit(cache=True)
def expense_path(
    clock,
    opening,
    closing,
    funding,
    ticks,
    steps,
    minimum,
    notional,
    high,
    low,
    regular,
    alternate,
    gates,
    triggers,
    params,
    spread,
    slip,
    fee,
    capital,
    policy,
    limit,
    activate,
):
    continuation, goal, maker, sizing, turn, band = params
    times, count = closing.shape
    quantity = np.zeros(count)
    planned = np.zeros(count)
    reserve = np.zeros(count)
    result = np.zeros(times)
    units = np.zeros((times, count))
    expense = np.zeros(times)
    paid = np.zeros(times)
    fills = np.zeros(times)
    gross = np.zeros(times)
    available = capital
    per_leg = capital / count
    plans = np.empty(count)
    details = np.zeros((times, 5))
    active = False
    was_active = False
    profitable = 0
    for i in range(times):
        stamp = clock[i]
        prior = available
        gain = 0.0
        use_hedge = continuation == 1 and i > 0 and (triggers[i] or (active and profitable >= 18))
        was_active = active
        active = use_hedge
        profitable = 0
        allow_exit = use_hedge or gates[i]
        regulation = policy if stamp >= activate else 0
        budget = limit * prior if regulation else math.inf
        trade_cap = capital
        if regulation == 2:
            trade_cap = min(capital, budget)
        if regulation == 3:
            trade_cap = budget
        per_leg = trade_cap / count
        requested = 0.0
        open_value = prior
        for j in range(count):
            q = quantity[j]
            price = opening[i, j]
            last = closing[i, j]
            tick = ticks[i, j]
            previous = closing[i - 1, j] if i else price
            intent = alternate[i, j] if use_hedge else regular[i, j]
            target = intent * trade_cap
            size = math.floor(abs(target) / price / steps[j] + 1.0e-9) * steps[j]
            change = (
                math.copysign(size, target) if size >= minimum[j] and size * price >= notional[j] else 0.0
            )
            open_value += q * (price - previous) + reserve[j] - q * funding[i, j]
            if sizing and not use_hedge:
                due = (stamp // 3600) % turn == 0
                restore = was_active
                adjust = (
                    abs(change - q) * price >= band * per_leg
                    or change * q < 0
                    or abs(q) * price > 1.2 * per_leg
                )
                if not restore and not (due and adjust):
                    change = q
            elif q * intent > 0 and (use_hedge or abs(intent - planned[j]) < 1.0e-10):
                if not (continuation == 1 and stamp % 86400 == 0 and abs(q) * price > 1.2 * per_leg):
                    change = q
            trade = abs(change - q)
            if trade < minimum[j] - 1.0e-8 * steps[j] or (change != 0.0 and trade * price < notional[j]):
                change = q
                trade = 0.0
            plans[j] = change
            requested += abs(change) * price
        ratio = 1.0
        if requested > budget and requested > 0.0:
            ratio = budget / requested
            details[i, 0] = 1
        immediate = 0.0
        for j in range(count):
            q = quantity[j]
            price = opening[i, j]
            last = closing[i, j]
            tick = ticks[i, j]
            previous = closing[i - 1, j] if i else price
            intent = alternate[i, j] if use_hedge else regular[i, j]
            change = plans[j]
            if ratio < 1.0:
                size = math.floor(abs(change) * ratio / steps[j] + 1.0e-9) * steps[j]
                change = math.copysign(size, change) if size >= minimum[j] else 0.0
                increasing = change * q < 0.0 or abs(change) > abs(q)
                if increasing and abs(change - q) * price < notional[j]:
                    change = 0.0 if q * change < 0 else q
                if abs(change - q) < minimum[j] - 1.0e-8 * steps[j]:
                    change = q if abs(change) >= abs(q) else 0.0
            trade = abs(change - q)
            immediate += abs(change) * price
            cost = 0.0
            debit = q * funding[i, j]
            paid[i] += debit
            if trade > 1.0e-10:
                cost = trade * price * ((slip + fee) / 1.0e4 + 0.5 * max(tick / price, spread / 1.0e4))
                expense[i] += cost
                open_value -= cost
                fills[i] += 1
            start = q * (price - previous) + reserve[j] - cost - debit
            sold = False
            execution = last
            if allow_exit and change != 0.0:
                if use_hedge:
                    basis = (per_leg * goal / 1.0e4 - start + change * price) / (
                        change - abs(change) * maker / 1.0e4
                    )
                    target_price = max(price + tick, basis) if change > 0 else min(price - tick, basis)
                else:
                    target_price = price * (1.0 + math.copysign(goal, change) / 1.0e4)
                level = tick * (
                    math.ceil(target_price / tick) if change > 0 else math.floor(target_price / tick)
                )
                sold = high[i, j] >= level + tick * 0.999 if change > 0 else low[i, j] <= level - tick * 0.999
                if sold:
                    execution = level
                    maker_fee = abs(change) * execution * maker / 1.0e4
                    expense[i] += maker_fee
                    fills[i] += 1
                    start -= maker_fee
            quantity[j] = 0.0 if sold else change
            units[i, j] = quantity[j]
            planned[j] = intent
            gross[i] += abs(quantity[j]) * last
            reserve[j] = (
                abs(quantity[j]) * last * ((slip + fee) / 1.0e4 + 0.5 * max(tick / last, spread / 1.0e4))
            )
            leg = start + change * (execution - price) - reserve[j]
            gain += leg
            profitable += int(leg > 1.0e-9)
        if regulation and immediate > budget + 1.0e-5:
            raise ValueError("实际名义金额超出事前净值预算")
        details[i, 1] = immediate / max(1.0e-8, prior)
        details[i, 2] = immediate / max(1.0e-8, open_value)
        details[i, 3] = open_value
        details[i, 4] = abs(immediate - requested)
        available = prior + gain
        if available <= 0.0:
            result[i] = -prior
            break
        result[i] = gain
    expense[-1] += reserve.sum()
    return result, expense, paid, fills, gross, units, details


def analyze(market, proposal, expense, delay, policy, limit, start):
    ref = market.view
    p = ref.panel
    order = proposal.prepared
    fills = market.minute
    entrance = {0: p.open, 60: fills["minute"], 180: fills["late"]}[delay]
    return expense_path(
        p.time,
        entrance,
        p.close,
        p.funding,
        np.broadcast_to(p.ticks, p.open.shape),
        ref.step,
        ref.minimum,
        ref.min_amount,
        fills["hi"],
        fills["lo"],
        proposal.proposals[0],
        proposal.secondary[0],
        order.limits,
        order.trigger,
        order.parameters,
        expense.spread,
        expense.slippage,
        expense.commission,
        10000.0,
        policy,
        limit,
        start,
    )
