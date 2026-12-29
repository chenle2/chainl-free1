from __future__ import annotations

import math
from decimal import ROUND_FLOOR

from .feedback import require, stable_sum
from .margin_quote import failure, funding_at, margin
from .observed_top import amount, first_snapshot
from .paper import executable
from .public_marks import Holding


def quote_sequence(rows, symbol, first, due, max_age, limit):
    gate = first["received"]
    require(due <= gate < due + limit and first["symbol"] == symbol and first["timely"], "到期报价不合格")
    output = [first]
    for entry in sorted((r for r in rows if r[0] == symbol and r[1] > gate), key=lambda r: r[1]):
        received, current = first_snapshot([entry], [symbol], due, max_age, limit)
        if received is None or current[symbol]["event"] <= gate:
            continue
        output.append(current[symbol])
        gate = received
    return output


def check_position(holding, moment, mark, charge, fees, wallet):
    adverse = mark[2] if holding.side > 0 else mark[1]
    require(0 < mark[2] <= mark[3] <= mark[1] < math.inf, "未取得完整标记")
    remaining = margin(holding, adverse, charge, wallet["leverage"], wallet["maintenance"], fees)
    if remaining <= 0:
        tag = "首分钟强平顺序未知" if moment * 1000 < holding.order["snapshot"] else "触及模拟强平"
        return failure(tag, moment, remaining, holding.order["symbol"])
    return None


def end_inventory(wallet, start, first, markets, terms, limit):
    active = {leg["symbol"]: Holding(leg) for leg in wallet["trades"]}
    require(len(active) == len(wallet["trades"]) <= 2, "模拟持仓重复")
    until = first // 60000 * 60
    for stamp in range(start, until, 60):
        value = 0.0
        for name, leg in active.items():
            tape, marks, rates = markets[name]
            i = (stamp - start) // 60
            require(i < min(len(tape), len(marks)), "缺少完整分钟")
            if leg.left > 1e-9 and (stamp + 60) * 1000 > leg.order["snapshot"]:
                error = check_position(leg, stamp, marks[i], funding_at(leg, stamp, rates), terms, wallet)
                if error:
                    return active, error
            value += leg.minute(stamp, marks[i], tape[i], rates, terms)
        reason = "账户日损" if value <= -terms["日损"] else "达到利润触发额" if value >= limit else ""
        if reason:
            for leg in active.values():
                if not leg.due and leg.left > 1e-9 and leg.order["snapshot"] < (stamp + 60) * 1000:
                    leg.due = True
                    leg.ambiguous = leg.order["snapshot"] > stamp * 1000
                    leg.reason = reason
    if any(v.ambiguous for v in active.values()):
        return active, failure("首分钟触发顺序未知", start, None, None)
    return active, None


def sell_piece(leg, book, term, share):
    require(0 < share <= 1 and book["symbol"] == leg.order["symbol"], "成交比例或方向有误")
    side = "bids" if leg.side > 0 else "asks"
    _, volume = book["book"][side][0]
    step = amount(leg.order["step"])
    units = (amount(volume) * amount(share) / step).to_integral_value(rounding=ROUND_FLOOR)
    size = min(leg.left, float(units * step))
    if size <= 1e-10:
        return
    price = executable(book["book"], -leg.side * size, {"slippage": term["滑点"], "spread": 0.0})
    stop = float(leg.order["stop"])
    if leg.reason == "单笔保护" and (price - stop) * leg.side > 0:
        price = stop
    leg.sell(book["received"], size, price, term["交易费"] / 10000, leg.reason or "到期")


def finish_leg(leg, offers, wallet, market, start, term, share):
    name = leg.order["symbol"]
    _, marks, rates = market
    minute_index = offers[0]["received"] // 60000
    last = minute_index * 60000 - 1
    count = len(leg.pieces)
    saved = offers[0]
    for book in offers:
        if leg.left < 1e-9:
            break
        stamp = book["received"]
        require(stamp > last and book["timely"], "首档更新次序有误")
        for when, rate, price in rates:
            if last < when <= stamp and when > leg.order["snapshot"]:
                require(price > 0 or rate == 0, "资金费缺少标记")
                leg.cost += leg.side * leg.left * price * rate
        while minute_index < stamp // 60000:
            minute = minute_index * 60
            minute_index += 1
            index = (minute - start) // 60
            if index >= len(marks):
                return failure("等待平仓期间标记缺失", minute, None, name), None
            error = check_position(leg, minute, marks[index], 0.0, term, wallet)
            if error:
                return error, None
            worst = marks[index][2 if leg.side > 0 else 1]
            if not leg.due and (worst - float(leg.order["stop"])) * leg.side <= 0:
                leg.due = True
                leg.reason = "单笔保护"
        level = book["book"]["bids" if leg.side > 0 else "asks"][0]
        buffer = margin(leg, float(level[0]), 0.0, wallet["leverage"], wallet["maintenance"], term)
        if buffer <= 0:
            return failure("退出报价保证金不足", stamp // 1000, buffer, name), None
        sell_piece(leg, book, term, share)
        last = stamp
        saved = book
    if leg.left >= 1e-9:
        status = failure("观察期末仍未平仓", saved["received"] // 1000, None, name)
        status["remaining"] = leg.left
        status["exits"] = leg.pieces
        return status, None
    result = leg.close(saved, term, rates)
    result["batches"] = len(leg.pieces) - count
    return None, result


def partial_exit(wallet, start, markets, sequences, first, term, target, share):
    require(all(v[0]["received"] == first for v in sequences.values()), "共同结算时点不符")
    active, error = end_inventory(wallet, start, first, markets, term, target)
    if error:
        return error
    results = {}
    failures = []
    for name, leg in active.items():
        error, result = finish_leg(leg, sequences[name], wallet, markets[name], start, term, share)
        if error:
            failures.append(error)
        else:
            results[name] = result
    if failures:
        return {**failures[0], "failures": failures, "legs": results}
    finish = max([first] + [int(q["time"]) for v in results.values() for q in v["exits"]])
    totals = {k: stable_sum(v[k] for v in results.values()) for k in ("gross", "fee", "funding", "net")}
    require(abs(totals["gross"] - totals["fee"] - totals["funding"] - totals["net"]) < 1e-7, "分批损益有误")
    return {
        **totals,
        "valid": True,
        "finish": finish,
        "delay": (finish - first) / 1000,
        "legs": results,
        "batches": sum(v["batches"] for v in results.values()),
        "perHour": totals["net"] * 3600000 / (finish - start * 1000),
    }
