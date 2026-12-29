from __future__ import annotations

import math
from decimal import ROUND_FLOOR, Decimal

from .feedback import require, stable_sum
from .leveraged_day import coverage
from .observed_top import amount, opening
from .public_marks import Holding


def resize(order, terms, allocation, move_bps):
    reference = amount(order["reference"])
    step = amount(order["step"])
    require(
        all(terms[k] is not None for k in ("minimum", "maximum", "step", "tick"))
        and step == amount(terms["step"])
        and amount(order["tick"]) == amount(terms["tick"]),
        "交易单位不一致",
    )
    require(allocation > 0 and reference > 0 and step > 0 and amount(move_bps) > 0, "无效的名义仓位")
    quantity = (allocation / (reference * (1 + amount(move_bps) / 10000) * step)).to_integral_value(
        rounding=ROUND_FLOOR
    ) * step
    lower = min(amount(order[k]) for k in ("mark", "limit", "reference"))
    upper = reference * (1 + amount(move_bps) / 10000)
    if not amount(terms["minimum"]) <= quantity <= amount(terms["maximum"]):
        return None, "下单单位限制"
    if quantity * lower < amount(order["minimum"]):
        return None, "低于成交门槛"
    maximum = amount(terms["notional_max"])
    if maximum > 0 and quantity * upper > maximum:
        return None, "超过合约金额限制"
    return {**order, "qty": str(quantity), "budget": str(allocation)}, None


def sized_orders(orders, limits, profiles, initial, rules):
    result = []
    for leverage, scale in profiles:
        require(1 <= leverage and 0 < scale <= leverage and initial > 0, "保证金预算不符")
        selected = []
        skipped = {}
        alloc = amount(initial) * amount(scale) / max(1, len(orders))
        for item in orders:
            name = item["symbol"]
            updated, reason = resize(item, limits[name], alloc, rules["move"])
            if updated is None:
                skipped[name] = reason
            else:
                selected.append(updated)
        result.append({"leverage": leverage, "factor": scale, "orders": selected, "skipped": skipped})
    return result


def funding_at(position, stamp, rates):
    return stable_sum(
        position.side * position.left * price * rate
        for ms, rate, price in rates
        if stamp * 1000 <= ms < (stamp + 60) * 1000 and ms > position.order["snapshot"]
    )


def margin(position, adverse, funding, leverage, maintenance, fees):
    leg = position.order
    remaining = position.left
    paid = float(leg["fee"]) * remaining / float(leg["qty"])
    return float(
        coverage(
            float(leg["entry"]),
            position.side * remaining,
            adverse,
            paid + max(0.0, position.cost + funding),
            leverage,
            maintenance,
            float(leg["tick"]),
            fees["交易费"] / 10000,
            fees["滑点"] / 10000,
        )
    )


def enlarged_book(sized, allow, quotes, fees, rules, maintenance):
    leverage = sized["leverage"]
    ceiling = amount(fees["预算"]) * amount(sized["factor"])
    positions = []
    omitted = dict(sized["skipped"])
    cost = Decimal(0)
    for order in sized["orders"]:
        symbol = order["symbol"]
        if symbol not in allow:
            omitted[symbol] = "已按事前条件暂停"
            continue
        record, reason = opening(order, quotes[symbol], {**fees, "单笔": order["budget"]}, rules)
        if reason:
            omitted[symbol] = reason
            continue
        require(amount(record["notional"]) <= amount(order["budget"]), "成交超过预分配预算")
        if margin(Holding(record), float(record["stop"]), 0.0, leverage, maintenance, fees) <= 0:
            omitted[symbol] = "保护触发前保证金不足"
            continue
        positions.append(record)
        cost += amount(record["fee"])
    nominal = sum((amount(o["notional"]) for o in positions), Decimal(0))
    require(
        len(positions) <= 2 and nominal <= ceiling and nominal / leverage + cost <= amount(fees["预算"]),
        "超出账户余额或持仓额度",
    )
    return {
        "trades": positions,
        "skipped": omitted,
        "gross": float(nominal),
        "margin": float(nominal / leverage),
        "leverage": leverage,
        "factor": sized["factor"],
        "maintenance": maintenance,
        "initial": fees["预算"],
    }


def failure(reason, stamp, balance, symbol):
    return {"valid": False, "net": None, "error": reason, "at": stamp, "reserve": balance, "symbol": symbol}


def settle_exposure(wallet, start, finish, markets, exits, spec, profit):
    leverage = wallet["leverage"]
    maintenance = wallet["maintenance"]
    holdings = {item["symbol"]: Holding(item) for item in wallet["trades"]}
    require(
        len(holdings) == len(wallet["trades"]) <= 2 and start % 60 == 0 and finish > start * 1000,
        "持仓与观察期异常",
    )
    end = finish // 60000 * 60
    minima = {}
    marks = []
    flags = []
    for stamp in range(start, end, 60):
        total = 0.0
        for symbol, leg in holdings.items():
            trade, mark, rates = markets[symbol]
            i = (stamp - start) // 60
            require(
                len(mark) == len(trade) == (end - start) // 60 and exits[symbol]["received"] == finish,
                "分钟时间对不齐",
            )
            if leg.left > 1e-9 and leg.order["snapshot"] < (stamp + 60) * 1000:
                row = mark[i]
                require(0 < row[2] <= row[3] <= row[1] < math.inf, "标记价无效")
                bad = row[2] if leg.side > 0 else row[1]
                reserve = margin(leg, float(bad), funding_at(leg, stamp, rates), leverage, maintenance, spec)
                minima[symbol] = min(minima.get(symbol, reserve), reserve)
                if reserve <= 0:
                    why = "首分钟强平顺序未知" if stamp * 1000 < leg.order["snapshot"] else "触及模拟强平"
                    return failure(why, stamp, reserve, symbol)
            total += leg.minute(stamp, mark[i], trade[i], rates, spec)
        marks.append([stamp + 60, total])
        reason = "达到利润触发额" if total >= profit else "账户日损" if total <= -spec["日损"] else ""
        if reason:
            for symbol, leg in holdings.items():
                if not leg.due and leg.left > 1e-9 and leg.order["snapshot"] < (stamp + 60) * 1000:
                    leg.due = True
                    leg.reason = reason
                    leg.ambiguous = leg.order["snapshot"] > stamp * 1000
                    flags.append([stamp + 60, symbol, reason])
    done = {}
    for symbol, leg in holdings.items():
        book = exits[symbol]
        if leg.left > 1e-9:
            direction = "bids" if leg.side > 0 else "asks"
            price, size = map(float, book["book"][direction][0])
            if size + 1e-10 < leg.left:
                return failure("首档平仓量不足", finish // 1000, minima.get(symbol), symbol)
            reserve = margin(
                leg,
                price,
                funding_at(leg, end, [r for r in markets[symbol][2] if r[0] <= finish]),
                leverage,
                maintenance,
                spec,
            )
            minima[symbol] = min(minima.get(symbol, reserve), reserve)
            if reserve <= 0:
                return failure("退出报价保证金不足", finish // 1000, reserve, symbol)
        done[symbol] = leg.close(book, spec, markets[symbol][2])
        if done[symbol]["firstMinuteUnclear"]:
            return failure("首分钟触发顺序未知", start, minima.get(symbol), symbol)
    sums = {
        field: stable_sum(leg[field] for leg in done.values()) for field in ("net", "gross", "fee", "funding")
    }
    require(abs(sums["net"] - sums["gross"] + sums["fee"] + sums["funding"]) < 1e-7, "账户损益核对失败")
    path = [r[1] for r in marks] + [sums["net"]]
    return {
        **sums,
        "valid": True,
        "legs": done,
        "reserve": minima,
        "signals": flags,
        "minimum": min(path),
        "maximum": max(path),
        "nav": spec["预算"] + sums["net"],
        "perHour": sums["net"] * 3600000 / (finish - start * 1000),
    }
