from __future__ import annotations

import math
from collections import defaultdict
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from .feedback import require

BPS = Decimal(10000)


def first_snapshot(rows, names, start, age, duration):
    require(age > 0 and duration > 0 and len(set(names)) == len(names), "报价条件无效")
    if not names:
        return start, {}
    ticks = defaultdict(dict)
    for name, received, event, bid, ask, buy, sell in rows:
        if name not in names or not start <= received < start + duration:
            continue
        if not isinstance(event, int) or not start <= event <= received or received - event > age:
            continue
        if (
            any(x is None or not math.isfinite(x) for x in (bid, ask, buy, sell))
            or not 0 < bid < ask
            or min(buy, sell) < 0
        ):
            continue
        require(name not in ticks[received], "报价时点重复")
        ticks[received][name] = {
            "symbol": name,
            "timely": True,
            "received": received,
            "event": event,
            "source": "bookTicker",
            "book": {"bids": [[bid, buy]], "asks": [[ask, sell]]},
        }
    for stamp in sorted(ticks):
        if set(ticks[stamp]) == set(names):
            return stamp, ticks[stamp]
    return None, {}


def amount(v):
    number = Decimal(str(v))
    require(number.is_finite(), "价格或数量非有限数值")
    return number


def opening(order, quote, terms, rules):
    require(order["symbol"] == quote["symbol"] and quote["timely"], "报价与入场目标不符")
    bid, bid_qty = map(amount, quote["book"]["bids"][0])
    ask, ask_qty = map(amount, quote["book"]["asks"][0])
    side = order["side"]
    require(0 < bid < ask and side in (-1, 1), "报价或方向异常")
    qty = amount(order["qty"])
    tick = amount(order["tick"])
    limit = amount(order["limit"])
    minimum = amount(order["minimum"])
    require(qty > 0 and tick > 0 and limit > 0 and minimum > 0, "开仓参数无效")
    mid = (bid + ask) / 2
    spread = (ask - bid) * BPS / mid
    if spread > amount(rules["max_spread"]):
        return None, "首档价差超限"
    price, depth = (ask, ask_qty) if side == 1 else (bid, bid_qty)
    if depth < qty * amount(rules["depth_multiple"]):
        return None, "首档可见数量不足"
    slipped = price * (1 + side * amount(terms["滑点"]) / BPS)
    if (slipped - limit) * side > 0:
        return None, "滑点后超过限价"
    if min(mid, slipped) * qty < minimum or slipped * qty > amount(terms["单笔"]):
        return None, "首档成交金额超出范围"
    rounding = ROUND_CEILING if side == 1 else ROUND_FLOOR
    stop = (slipped * (1 - side * amount(terms["止损"])) / tick).to_integral_value(rounding=rounding) * tick
    if min((slipped - stop) * side, (amount(order["mark"]) - stop) * side) <= 0:
        return None, "保护价不可用"
    fee = slipped * qty * amount(terms["交易费"]) / BPS
    cost = (
        abs(slipped - stop) * qty + fee + qty * stop * (amount(terms["交易费"]) + amount(terms["滑点"])) / BPS
    )
    return {
        **order,
        "entry": str(slipped),
        "fee": str(fee),
        "notional": str(qty * slipped),
        "stop": str(stop),
        "loss_at_stop": str(cost),
        "snapshot": quote["received"],
        "exchange": quote["event"],
        "spread_bps": str(spread),
        "visible": str(depth),
        "levels": 1,
    }, None


def allocate(orders, books, terms, rules):
    candidates = orders["selected"]
    require(
        len(candidates) <= 2 and len({r["symbol"] for r in candidates}) == len(candidates), "开仓目标重复"
    )
    choices = {}
    for v in candidates:
        name = v["symbol"]
        require(
            orders["published"] < orders["at"] * 1000 <= books[name]["event"] <= books[name]["received"],
            "意向或报价时间越界",
        )
        choices[name] = opening(v, books[name], terms, rules)
    result = {}
    for name, allowed in orders["decisions"].items():
        require(set(allowed) <= choices.keys(), "存在未核准的标的")
        positions = []
        skipped = {}
        loss = Decimal(0)
        total = Decimal(0)
        for symbol, (leg, issue) in choices.items():
            if symbol not in allowed:
                skipped[symbol] = "预先暂停新仓"
                continue
            if issue:
                skipped[symbol] = issue
                continue
            if loss + amount(leg["loss_at_stop"]) > amount(terms["日损"]):
                skipped[symbol] = "合并预计损失超限"
                continue
            total += amount(leg["notional"])
            loss += amount(leg["loss_at_stop"])
            positions.append(leg)
        require(total <= amount(terms["总额"]), "超过账户总限额")
        result[name] = {
            "trades": positions,
            "skipped": skipped,
            "initial": terms["预算"],
            "gross": float(total),
        }
    return result
