from __future__ import annotations

from decimal import ROUND_FLOOR, Decimal

from .feedback import require
from .margin_quote import resize
from .observed_top import amount


def visible_samples(rows, order, decision, params):
    start = decision - params["观察秒"] * 1000
    ceiling = decision - params["最大末龄秒"] * 1000
    values = []
    for name, received, event, bid, ask, buy, sell in rows:
        if name != order["symbol"] or not start <= received < decision:
            continue
        if not isinstance(event, int) or not 0 <= received - event <= params["时效毫秒"]:
            continue
        if any(v is None for v in (bid, ask, buy, sell)) or not (0 < bid < ask and min(buy, sell) >= 0):
            continue
        quantity = amount(sell if order["side"] > 0 else buy)
        values.append((received, quantity))
    values.sort()
    require(len({v[0] for v in values}) == len(values), "相同时间的报价重复")
    if len(values) < params["有效数"] or values[-1][0] < ceiling:
        return []
    return [v for _, v in values]


def adjusted_quantity(desired, visible, ratio, step):
    require(desired > 0 and visible >= 0 and ratio >= 1 and step > 0, "额度或可见数量异常")
    return (min(desired, visible / ratio) / step).to_integral_value(rounding=ROUND_FLOOR) * step


def order_size(full, original, terms, samples, mode, params, rules):
    require(
        0 <= mode < len(params["规则"])
        and full["symbol"] == original["symbol"]
        and full["side"] == original["side"],
        "订单目标不一致",
    )
    if mode == 0:
        return original.copy(), None
    if mode == 1:
        return full.copy(), None
    if mode in (6, 7):
        return resize(
            full, terms, min(amount(full["budget"]), Decimal(12 if mode == 6 else 24)), rules["move"]
        )
    fallback = (original.copy(), None) if mode == 8 else (None, "事前深度不足")
    if not samples:
        return fallback
    percentile = {2: 25, 3: 50, 4: 10, 8: 25}
    if mode == 5:
        depth = samples[-1]
    else:
        depth = sorted(samples)[(len(samples) - 1) * percentile[mode] // 100]
    quantity = adjusted_quantity(amount(full["qty"]), depth, amount(params["最低倍数"]), amount(full["step"]))
    lower = min(amount(full[k]) for k in ("reference", "limit", "mark"))
    if quantity < amount(terms["minimum"]) or quantity * lower < amount(full["minimum"]):
        return fallback
    require(quantity <= amount(terms["maximum"]) and quantity <= amount(full["qty"]), "数量超限")
    return {**full, "qty": str(quantity)}, None


def adapt_order_set(sized, small, terms, observed, mode, params, rules):
    by_name = {r["symbol"]: r for r in small}
    adjusted = []
    skipped = {} if mode == 0 else dict(sized["skipped"])
    for order in small if mode == 0 else sized["orders"]:
        name = order["symbol"]
        item, reason = order_size(order, by_name[name], terms[name], observed[name], mode, params, rules)
        if item is None:
            skipped[name] = reason
        else:
            adjusted.append(item)
    return {**sized, "orders": adjusted, "skipped": skipped}
