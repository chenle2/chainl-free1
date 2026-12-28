from __future__ import annotations
from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING

D = Decimal
ZERO = D("0")
BPS = D("10000")


def number(value):
    converted = D(str(value))
    if not converted.is_finite():
        raise ValueError("非有限数值")
    return converted


def down(value, step):
    return (value / step).to_integral_value(rounding=ROUND_FLOOR) * step


def up(value, step):
    return (value / step).to_integral_value(rounding=ROUND_CEILING) * step


def limits(row):
    if row["status"] != "TRADING" or row["quoteAsset"] != "USDT" or "LIMIT" not in row["orderTypes"]:
        raise ValueError("不可下限价单")
    mapping = {i["filterType"]: i for i in row["filters"]}
    notional = mapping.get("NOTIONAL") or mapping.get("MIN_NOTIONAL")
    step = mapping["LOT_SIZE"]
    price = mapping["PRICE_FILTER"]
    if not notional:
        raise ValueError("成交额条件缺失")
    return dict(
        step=step["stepSize"],
        minimum=step["minQty"],
        maximum=step["maxQty"],
        tick=price["tickSize"],
        minimum_price=price["minPrice"],
        maximum_price=price["maxPrice"],
        notional=notional.get("minNotional", notional.get("notional")),
        notional_max=notional.get("maxNotional", "0"),
    )


def choose(names, primary, variants, known_spot, risks):
    choices = {}
    for variant in variants:
        key = "13" if variant == 5 else ("53" if variant == 6 else "52")
        acceptable = D(".015") if variant == 6 else D(".005")
        weights = primary[key]
        if len(names) != len(weights) or len(set(names)) != len(names):
            raise ValueError("策略名单不完整")
        scores = {name: number(value) for name, value in zip(names, weights, strict=True)}
        candidates = []
        for sign in (1, -1):
            if (sign == 1 and variant == 1) or (sign == -1 and variant in (2, 3)):
                continue
            valid = [
                s
                for s in names
                if sign * scores[s] >= acceptable
                and (sign == 1 or not risks[s])
                and (variant not in (3, 4) or s in known_spot)
            ]
            valid.sort(key=lambda s: (-round(abs(scores[s]), 10), s))
            candidates.append([sign, valid])
        choices[str(variant)] = candidates
    return choices


def estimate(book, rules, side, amount, config):
    bid = number(book["bids"][0][0])
    ask = number(book["asks"][0][0])
    if side not in (1, -1) or not ZERO < bid < ask:
        raise ValueError("无效买卖盘")
    mid = (bid + ask) / 2
    tick = number(rules["tick"])
    step = number(rules["step"])
    if tick <= ZERO or step <= ZERO:
        raise ValueError("精度无效")
    spread = (ask - bid) / mid * BPS
    if spread > number(config["spread"]):
        return None, "价差"
    drift = number(config["drift"]) / BPS
    bound = down(mid * (1 + drift), tick) if side > 0 else up(mid * (1 - drift), tick)
    reserve = number(config["cushion"]) / BPS
    qty = down(amount / (mid * (1 + drift)), step)
    maximum = number(rules["maximum"])
    if qty < number(rules["minimum"]) or qty > maximum:
        return None, "数量限制"
    gross = qty * bound
    if min(qty * mid, gross) < number(rules["notional"]) * (1 + reserve):
        return None, "最小下单额"
    allowed = number(rules["notional_max"])
    if allowed > 0 and gross > allowed:
        return None, "最大下单额"
    high = number(rules["maximum_price"])
    if bound < number(rules["minimum_price"]) or (high > 0 and bound > high):
        return None, "价格限制"
    if max(gross, qty * mid) > number(config["maximum"]):
        return None, "金额上限"
    wanted = qty
    value = ZERO
    depth = ZERO
    used = 0
    for px, volume in book["asks" if side > 0 else "bids"]:
        price = number(px)
        if (price - bound) * side > 0:
            break
        offered = number(volume)
        depth += offered
        if wanted <= 0:
            continue
        taken = min(wanted, offered)
        value += taken * price
        wanted -= taken
        used += 1
    if wanted > 0 or depth < qty * number(config["depth_ratio"]):
        return None, "有效深度不足"
    average = value / qty
    fill = average * (1 + side * number(config["slip"]) / BPS)
    if (fill - bound) * side > 0:
        return None, "价格保护"
    return dict(
        limit=str(bound),
        qty=str(qty),
        average=str(average),
        entry=str(fill),
        notional=str(qty * fill),
        mid=str(mid),
        spread=str(spread),
        levels=used,
        visible=str(depth),
    ), None


def rank_orders(candidates, books, rules, config, spot):
    orders = []
    blocked = []
    for side, queue in candidates:
        if spot and side < 0:
            raise ValueError("现货不允许空头")
        for name in queue:
            if name not in books or name not in rules:
                blocked.append([name, "缺有效报价或规则"])
                continue
            result, reason = estimate(books[name], rules[name], side, number(config["amount"]), config)
            if reason:
                blocked.append([name, reason])
                continue
            px = number(result["entry"])
            tick = number(rules[name]["tick"])
            stop = px * (1 - number(config["stop"]) * side)
            profit = px * (1 + number(config["take"]) * side)
            exit_stop = up(stop, tick) if side > 0 else down(stop, tick)
            exit_take = down(profit, tick) if side > 0 else up(profit, tick)
            if side * (px - exit_stop) <= 0 or side * (exit_take - px) <= 0:
                blocked.append([name, "价位精度不满足止盈止损"])
                continue
            orders.append(dict(symbol=name, side=side, stop=str(exit_stop), take=str(exit_take), **result))
            break
    if (
        len({v["symbol"] for v in orders}) != len(orders)
        or len(orders) > 2
        or sum(number(r["notional"]) for r in orders) > number(config["total"])
    ):
        raise ValueError("超过持仓限制")
    return orders, blocked
