from __future__ import annotations

import math

from .attribution import midpoint
from .book_receipt import validate
from .loss_attribution import books
from .paper import executable
from .trader_outcomes import HOUR, adjust, liquidation_value, prices_at
from .trader_view import known_positions


def restore(quantity, goal, orders, cost, volume, stamp, equity):
    cash = 0.0
    commissions = 0.0
    trades = 0
    gross = 0.0
    amount = 0.0
    for name, new in goal.items():
        delta = new - quantity[name]
        if abs(new) <= 1.0e-10 and abs(delta) <= 1.0e-10:
            continue
        item = orders.get(name)
        if item is None:
            return None
        at = item["time"]
        book = item["book"]
        validate(item, stamp, name, at)
        if not stamp * 1000 <= at < (stamp + 120) * 1000 or book["E"] < stamp * 1000:
            raise ValueError("恢复仓位时缺少当轮的有效盘口")
        price = midpoint(book)
        gross += abs(new) * price
        if abs(delta) <= 1.0e-10:
            continue
        rules = item["rules"]
        units = abs(delta) / rules["step"]
        reducing = new * quantity[name] >= 0 and abs(new) < abs(quantity[name])
        if abs(units - round(units)) > 1.0e-6 or abs(delta) + 1.0e-10 < rules["minimum"]:
            return None
        if not reducing and abs(delta) * price < rules["notional"]:
            return None
        parameters = cost
        if volume:
            if not reducing and abs(new) * price > min(0.25 * equity, 0.0025 * volume[name]) + 1.0e-7:
                return None
            rate = abs(delta) * price / max(1.0, volume[name] * 0.001)
            parameters = dict(cost, slippage=cost["slippage"] * (1.0 + math.sqrt(rate)))
        try:
            filled = executable(book, delta, parameters)
        except ValueError as exc:
            if "深度不足" in str(exc):
                return None
            raise
        fee = abs(delta) * filled * cost["commission"] / 1.0e4
        cash -= delta * filled + fee
        amount += abs(delta) * filled
        commissions += fee
        trades += 1
    if gross + commissions > equity:
        return None
    return cash, commissions, trades, amount


def control_goal(state, stamp, books_at, prior):
    costs = 0.0
    fees = 0.0
    position = prior.copy()
    for trade in state["trades"]:
        if not stamp * 1000 <= trade["ts"] < (stamp + HOUR) * 1000:
            continue
        symbol = trade["symbol"]
        if trade.get("passive"):
            continue
        if symbol not in books_at or trade["ts"] > books_at[symbol]["time"]:
            return None
        position[symbol] += trade["quantity"]
        costs -= trade["price"] * trade["quantity"] + trade["fee"]
        fees += trade["fee"]
    return position, costs, fees


def resumption(folder, aligned, extra, state, rows, plan, rates, options):
    spec = plan["scene"]
    stamp = spec["stamp"]
    restart = stamp + HOUR
    entries = prices_at(aligned, extra, spec["scope"], stamp)
    post = prices_at(aligned, extra, spec["scope"], restart)
    if not post or str(restart) not in rates:
        return {}
    before = books(folder.parent, restart)
    old, _ = known_positions(state["trades"], state["positions"], stamp)
    prior, _ = known_positions(state["trades"], state["positions"], restart)
    desired = control_goal(state, restart, post, prior)
    if desired is None:
        return {}
    target, reference, base_fees = desired
    initial = state.get("capital", state["scenario"]["notional"] * len(old))
    capital = initial + math.fsum(r["net"] for r in rows if r["end"] <= restart)
    signals = {item["boundary"]: item.get("allocation") or {} for item in state["forecasts"]}
    if restart not in signals:
        return {}
    volume = signals[stamp].get("volume")
    volume_next = signals[restart].get("volume")
    if volume is not None and volume_next is None:
        return {}
    cost = state["scenario"]["costs"]
    benchmark = liquidation_value(prior, before, cost)
    output = {}
    for key, proposal in options.items():
        if key == "scheduled":
            continue
        details = adjust(old, key, spec["vulnerable"], entries, cost, volume, stamp)
        if details is None:
            continue
        qty = details[0]
        difference = proposal["delta"]
        balance = difference + benchmark - liquidation_value(qty, before, cost)
        carry = 0.0
        for coin, ms, rate, mark in rates[str(restart)]:
            if coin not in qty or abs(prior[coin] - qty[coin]) < 1.0e-10:
                continue
            if mark is None or mark <= 0 or not restart * 1000 <= ms < (restart + 60) * 1000:
                raise ValueError("恢复时资金费率记录无效")
            carry += (prior[coin] - qty[coin]) * mark * rate
        result = restore(qty, target, post, cost, volume_next, restart, capital + difference)
        if result is None:
            continue
        cash, commissions, n, amount = result
        delta = balance + carry + cash - reference
        output[key] = dict(
            delta=delta,
            after=restart,
            first=difference,
            cost=delta - difference,
            funding=carry,
            fees=commissions,
            base_fees=base_fees,
            fills=n,
            turnover=amount,
        )
    return output
