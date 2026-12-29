from __future__ import annotations

from decimal import ROUND_FLOOR, Decimal

from .feedback import require, stable_sum
from .margin_quote import failure, funding_at, margin
from .observed_top import amount, first_snapshot, opening
from .partial_exit import check_position, finish_leg
from .public_marks import Holding


def attempts(first, rows, opentime, count, age):
    result = {}
    for name, book in first.items():
        last = book["received"]
        result[name] = [(0, book)]
        for index in range(1, count + 1):
            t = (opentime + 60 * index) * 1000
            stamp, seen = first_snapshot(rows, [name], t, age, 60000)
            if stamp is None or seen[name]["event"] <= last:
                continue
            result[name].append((index, seen[name]))
            last = stamp
    return result


def piece(request, book, prior, share, fees, rules, minimum, mark):
    wanted = amount(request["qty"])
    step = amount(request["step"])
    budget = amount(request["budget"])
    side = request["side"]
    remaining = wanted
    if prior:
        require(
            not prior.pieces and not prior.due and prior.order["symbol"] == request["symbol"],
            "禁止重新增加已退出仓位",
        )
        remaining -= amount(prior.order["qty"])
        budget -= amount(prior.order["notional"])
    if share < 1:
        price, size = map(amount, book["book"]["asks" if side > 0 else "bids"][0])
        price *= 1 + side * amount(fees["滑点"]) / 10000
        cap = min(remaining, budget / price, size * amount(share))
        chosen = (cap / step).to_integral_value(rounding=ROUND_FLOOR) * step
    else:
        chosen = remaining
    if chosen < amount(minimum) or chosen <= 0:
        return None, "不满足最小数量"
    adjusted = {**request, "qty": str(chosen), "mark": str(mark)}
    return opening(adjusted, book, {**fees, "单笔": str(budget)}, rules)


def merged_order(request, prior, fill, fees, limits):
    amount_held = amount(fill["qty"])
    cash = amount(fill["notional"])
    charged = amount(fill["fee"])
    protection = amount(fill["stop"])
    if prior:
        earlier = prior.order
        require(earlier["side"] == fill["side"] and earlier["snapshot"] < fill["snapshot"], "重复使用报价")
        amount_held += amount(earlier["qty"])
        cash += amount(earlier["notional"])
        charged += amount(earlier["fee"])
        protection = (max if fill["side"] == 1 else min)(protection, amount(earlier["stop"]))
    if (amount(fill["entry"]) - protection) * request["side"] <= 0:
        return None
    require(amount_held <= amount(request["qty"]) and cash <= amount(request["budget"]), "补足超出原始额度")
    joined = {
        **fill,
        "entry": str(cash / amount_held),
        "qty": str(amount_held),
        "notional": str(cash),
        "fee": str(charged),
        "stop": str(protection),
        "snapshot": prior.order["snapshot"] if prior else fill["snapshot"],
    }
    proposed = Holding(joined)
    if prior:
        proposed.cost = prior.cost
        proposed.minimum = prior.minimum
        proposed.maximum = prior.maximum
    if margin(proposed, float(protection), 0.0, limits["leverage"], limits["maintenance"], fees) <= 0:
        return None
    return proposed


def receive(request, prior, orderbook, minute, terms, fees, rules, limits, history, mode):
    index, book = orderbook
    if index and (mode == 1 and not prior):
        return prior, None
    if prior and (prior.due or prior.pieces or amount(prior.order["qty"]) >= amount(request["qty"])):
        return prior, None
    if index:
        mark = history[1][minute - 1][3]
        require(
            not any(int(r[0]) // 60000 == book["received"] // 60000 for r in history[2]),
            "补足时资金费顺序不明",
        )
    else:
        mark = request["mark"]
    portion = 1 if mode == 0 else limits["share"]
    fill, why = piece(request, book, prior, portion, fees, rules, terms["minimum"], mark)
    report = [request["symbol"], index, book["received"], book["event"], why, 0.0, 0.0, 0.0]
    if fill is None:
        return prior, report
    updated = merged_order(request, prior, fill, fees, limits)
    if updated is None:
        report[4] = "保护或保证金不足"
        return prior, report
    report[5:] = [float(fill["qty"]), float(fill["notional"]), float(updated.order["stop"])]
    return updated, report


def close_value(positions, series, markets, start, finish, conditions, fees, share):
    legs = {}
    errors = []
    for name, leg in positions.items():
        err, result = finish_leg(leg, series[name], conditions, markets[name], start, fees, share)
        if err:
            errors.append(err)
        else:
            legs[name] = result
    if errors:
        return {**errors[0], "failures": errors, "legs": legs}
    end = max([finish] + [r["time"] for v in legs.values() for r in v["exits"]])
    values = {k: stable_sum(v[k] for v in legs.values()) for k in ("net", "fee", "gross", "funding")}
    require(abs(values["net"] - values["gross"] + values["fee"] + values["funding"]) < 1e-7, "现金与费用不符")
    return {
        **values,
        "valid": True,
        "legs": legs,
        "finish": end,
        "extraSeconds": (end - finish) / 1000,
        "rate": values["net"] * 3600000 / (end - start * 1000),
    }


def replay(orders, series, openings, markets, start, finish, config, rules, terms, profile, selection):
    duration, mode, closing = selection
    require(
        len(orders) <= 2 and 0 <= mode <= 2 and 0 < closing <= 1 and 0 < profile["share"] <= 0.2,
        "入场参数不符",
    )
    offers = {}
    for item in orders:
        name = item["symbol"]
        for k, book in openings[name]:
            if k > duration:
                continue
            require(start * 1000 <= book["event"] <= book["received"] < finish, "报价时间越界")
            at = (book["received"] // 60000) * 60
            offers.setdefault(at, []).append((item, (k, book)))
    positions = {}
    trace = []
    halt = False
    for stamp in range(start, finish // 60000 * 60, 60):
        minute = (stamp - start) // 60
        recent = set()
        if not halt:
            for request, book in offers.get(stamp, []):
                name = request["symbol"]
                leg, update = receive(
                    request,
                    positions.get(name),
                    book,
                    minute,
                    terms[name],
                    config,
                    rules,
                    profile,
                    markets[name],
                    mode,
                )
                if update:
                    trace.append(update)
                if update and update[5] > 0:
                    positions[name] = leg
                    recent.add(name)
            notional = sum((amount(v.order["notional"]) for v in positions.values()), Decimal(0))
            fees = sum((amount(v.order["fee"]) for v in positions.values()), Decimal(0))
            require(
                notional <= amount(profile["limit"])
                and notional / amount(profile["leverage"]) + fees <= amount(config["预算"]),
                "逐仓分配超限",
            )
        value = 0.0
        for name, leg in positions.items():
            tape, mark, rates = markets[name]
            if leg.left > 1e-9:
                error = check_position(
                    leg, stamp, mark[minute], funding_at(leg, stamp, rates), config, profile
                )
                if error:
                    return trace, error
            value += leg.minute(stamp, mark[minute], tape[minute], rates, config)
            if name in recent and leg.due:
                return trace, failure("成交分钟保护顺序未知", stamp, None, name)
        if value >= profile["goal"] or value <= -config["日损"]:
            halt = True
            for name, leg in positions.items():
                if leg.left <= 1e-9 or leg.due:
                    continue
                if name in recent:
                    return trace, failure("入场时风险触发顺序未知", stamp, None, name)
                leg.due = True
                leg.reason = "达到利润触发额" if value > 0 else "账户日损"
    return trace, close_value(positions, series, markets, start, finish, profile, config, closing)
