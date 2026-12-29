from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

from .entry_memory import ACTIONS, identifier
from .feedback import require
from .observed_top import amount, opening
from .public_marks import settle


def price_steps(price, tick, offsets):
    require(price > 0 and tick > 0 and len(offsets) == 2 and 0 < offsets[0] < offsets[1], "影子报价参数错误")
    steps = []
    for minimum, bps in enumerate(offsets, 1):
        count = int((price * amount(bps) / (10000 * tick)).to_integral_value(rounding=ROUND_HALF_UP))
        steps.append(max(minimum, count) * tick)
    return steps


def dynamic_limit(limit, extreme, side, quote, tick):
    price = amount(quote["book"]["asks" if side > 0 else "bids"][0][0])
    distance = max(Decimal(0), (price - limit) * side)
    step = (distance / (2 * tick)).to_integral_value(rounding=ROUND_HALF_UP) * tick
    return limit + side * min(step, abs(extreme - limit))


def path(order, method, first, later, terms, limits, params):
    side = order["side"]
    tick = amount(order["tick"])
    raw = amount(order["limit"])
    offsets = price_steps(raw, tick, params["偏移"])
    limit = raw
    result = {"filled": False, "net": None, "limit": str(raw), "reason": None, "attempts": []}
    if method == ACTIONS[-1]:
        return {**result, "net": 0.0, "reason": "主动放弃"}
    if method in ACTIONS[1:3]:
        limit += side * offsets[ACTIONS.index(method) - 1]
    if min(limit, limit * amount(order["qty"]) - amount(order["minimum"])) < 0:
        return {**result, "reason": "改价后低于订单金额门槛", "net": 0.0, "limit": str(limit)}
    quotes = [first]
    if method in ACTIONS[3:5]:
        quotes.extend(later)
    for i, quote in enumerate(quotes):
        if quote is None:
            return {**result, "reason": "报价缺失"}
        if i and method == ACTIONS[3]:
            previous = quotes[i - 1]
            require(previous["received"] < quote["event"], "调价使用了未来盘口")
            limit = dynamic_limit(limit, raw + side * offsets[1], side, previous, tick)
        result["limit"] = str(limit)
        order_now = {**order, "limit": str(limit)}
        trade, issue = opening(order_now, quote, terms, limits)
        result["attempts"].append([quote["received"], str(limit), issue])
        if issue:
            continue
        if amount(trade["loss_at_stop"]) > amount(terms["日损"]) / 2:
            return {**result, "net": 0.0, "reason": "超出分配的保护预算"}
        result.update({"filled": True, "trade": trade, "reason": "成交"})
        return result
    result.update({"net": 0.0, "reason": result["attempts"][-1][2]})
    return result


def assess(order, times, quotes, final, market, scenario, terms, rules, spec):
    name = order["symbol"]
    start, end = times
    require(0 < start < end and len(quotes) == spec["等待分钟"] + 1, "观察区间或报价数目不符")
    outcomes = {}
    for method in ACTIONS:
        result = path(order, method, quotes[0], quotes[1:], terms, rules, spec)
        outcomes[method] = result
        if not result["filled"]:
            continue
        if final is None:
            result["reason"] = "缺少平仓报价"
            continue
        require(result["trade"]["snapshot"] < final["received"], "尚未到期")
        wallet = {"trades": [result["trade"]], "skipped": {}}
        try:
            value = settle(wallet, start, {name: market}, {name: final}, terms)
        except ValueError as error:
            if "深度不足" not in str(error):
                raise
            result["reason"] = "平仓数量不足"
            continue
        if not value["valid"]:
            result["reason"] = "首分钟保护顺序未核实"
            continue
        result.update(
            {
                "net": value["net"],
                "fee": value["fee"],
                "funding": value["funding"],
                "exits": value["legs"][name]["exits"],
            }
        )
    risk = float(order["qty"]) * float(order["reference"]) * spec["保护比例"]
    complete = all(v["net"] is not None for v in outcomes.values())
    decision = identifier(["公开最优价", name, order["side"], start])
    return {
        "id": decision,
        "symbol": name,
        "side": order["side"],
        "risk": risk,
        "start": start * 1000,
        "end": end,
        "known": end,
        "paths": outcomes,
        "complete": complete,
        "context": scenario,
        "shadowOnly": True,
        "accountCredit": 0.0,
    }
