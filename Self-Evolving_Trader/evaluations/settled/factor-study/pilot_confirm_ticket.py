from __future__ import annotations
import sys
import time
from pathlib import Path
from decimal import Decimal
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc
from pilot_signal_freeze import review, ROOT, KEY, SPEC, BASE, NAMES
from pilot_public_book import sample, ROOT as SNAPSHOTS
from pilot_realtime_tape import history
from pilot_order_policy import number, down, up, BPS, ZERO

D = Decimal
STEPS = {
    "move": "25",
    "cost": "7.5",
    "slip": "2",
    "minimum_buffer": "2",
    "max_spread": "20",
    "depth_multiple": "5",
    "fresh_ms": 2500,
}


def ideal(symbol, weight, reference, mark, terms):
    sign = 1 if weight > 0 else -1
    tick = number(terms["tick"])
    step = number(terms["step"])
    shift = number(STEPS["move"]) / BPS
    budget = number(SPEC["预算"]) * D(".98") * abs(weight)
    if not (0 < reference and 0 < mark and 0 < tick and 0 < step):
        return None, "缺少有效参考报价"
    if abs(weight) > D(".25000001"):
        raise ValueError("单币目标超限")
    qty = down(budget / (reference * (1 + shift)), step)
    limit = down(reference * (1 + shift), tick) if sign > 0 else up(reference * (1 - shift), tick)
    floor = number(terms["notional"]) * (1 + number(STEPS["minimum_buffer"]) / BPS)
    if qty < number(terms["minimum"]) or qty > number(terms["maximum"]):
        return None, "数量小于单笔要求或超过上限"
    if qty * min(reference, limit, mark) < floor:
        return None, "低于最小名义金额"
    upper = number(terms["maximum_price"])
    if limit < number(terms["minimum_price"]) or (upper > 0 and limit > upper):
        return None, "价格不在允许范围内"
    if qty * max(limit, reference, mark) > number(SPEC["每笔成交上限"]):
        return None, "超过单笔风险额度"
    return dict(
        symbol=symbol,
        side=sign,
        weight=str(weight),
        budget=str(budget),
        reference=str(reference),
        mark=str(mark),
        limit=str(limit),
        qty=str(qty),
        tick=str(tick),
        step=str(step),
        minimum=str(floor),
    ), None


def price_order(order, tape, stop):
    direction = order["side"]
    units = number(order["qty"])
    limit = number(order["limit"])
    tick = number(order["tick"])
    if not tape or not tape["timely"]:
        return None, "盘口时效不足"
    book = tape["book"]
    bid = number(book["bids"][0][0])
    ask = number(book["asks"][0][0])
    if not 0 < bid < ask:
        return None, "盘口报价交叉或缺失"
    mid = (bid + ask) / 2
    spread = (ask - bid) * BPS / mid
    if spread > number(STEPS["max_spread"]):
        return None, "买卖价差超限"
    available = ZERO
    cost = ZERO
    remaining = units
    levels = 0
    for px, size in book["asks" if direction > 0 else "bids"]:
        if (number(px) - limit) * direction > 0:
            break
        available += number(size)
        if not remaining:
            continue
        take = min(number(size), remaining)
        remaining -= take
        cost += number(px) * take
        levels += 1
    if remaining:
        return None, "限价范围未覆盖全部委托"
    if available < units * number(STEPS["depth_multiple"]):
        return None, "限价范围内可见数量低于五倍"
    assumed = cost / units * (1 + direction * number(STEPS["slip"]) / BPS)
    if (assumed - limit) * direction > 0:
        return None, "滑点后超出委托限价"
    if assumed * units > number(SPEC["每笔成交上限"]):
        return None, "成交金额超限"
    if min(assumed, mid) * units < number(order["minimum"]):
        return None, "成交金额不足"
    activation = assumed * (1 - number(stop) * direction)
    cut = up(activation, tick) if direction > 0 else down(activation, tick)
    if (assumed - cut) * direction <= 0 or (number(order["mark"]) - cut) * direction <= 0:
        return None, "保护触发价异常"
    if (
        tape["received"] - tape["opened"] > STEPS["fresh_ms"]
        or abs(tape["received"] - int(tape["event"])) > STEPS["fresh_ms"]
    ):
        return None, "报价超过时限"
    fee = assumed * units * number(STEPS["cost"]) / BPS
    planned = (
        abs(assumed - cut) * units + fee + units * cut * (number(STEPS["slip"]) + number(STEPS["cost"])) / BPS
    )
    return dict(
        **order,
        entry=str(assumed),
        fee=str(fee),
        notional=str(units * assumed),
        stop=str(cut),
        loss_at_stop=str(planned),
        snapshot=tape["received"],
        exchange=int(tape["event"]),
        spread_bps=str(spread),
        visible=str(available),
        levels=levels,
    ), None


def propose(plan, books, closed, setting):
    info = plan["data"]
    loss, slots, need_spot = setting
    symbols = info["universe"]
    candidates = []
    omit = []
    for j, name in enumerate(symbols):
        weight = number(info["scores"][j])
        if abs(weight) < D(".005"):
            continue
        if weight < 0 and info["warning"][j]:
            omit.append([name, "快速下跌风险"])
            continue
        if need_spot and name not in info["rules"]["spot"]["rules"]:
            omit.append([name, "缺少同名现货"])
            continue
        terms = info["rules"]["perp"]["rules"].get(name)
        if terms is None:
            omit.append([name, "合约不可用"])
            continue
        ticket, reason = ideal(
            name, weight, number(closed["perp"][-1, j, 3]), number(closed["mark"][-1, j, 3]), terms
        )
        if reason:
            omit.append([name, reason])
        else:
            candidates.append(ticket)
    candidates.sort(key=lambda row: (-round(abs(number(row["weight"])), 10), row["symbol"]))
    chosen = candidates[:slots]
    tickets = []
    for item in chosen:
        name = item["symbol"]
        priced, reason = price_order(item, books.get(name), loss)
        if reason:
            omit.append([name, reason])
        else:
            tickets.append(priced)
    if sum(number(item["notional"]) for item in tickets) > number(SPEC["总成交上限"]):
        raise ValueError("超出总仓位约束")
    if sum(number(item["loss_at_stop"]) for item in tickets) > number(SPEC["日内最大损失触发"]):
        raise ValueError("计划损失超出当日预算")
    return dict(wanted=chosen, orders=tickets, excluded=omit, terms=setting)


def decision(t, write):
    plan, sign = review(t, False)
    at = plan["action"]
    captured = sample(t, at, False)
    receipt = SNAPSHOTS / str(t) / f"books-{at}.json"
    closed = history(at)
    source = ROOT / "minutes" / str(at) / "receipt.json"
    books = {row["symbol"]: row for row in captured["rows"] if row["venue"] == "perp"}
    assert set(books).issubset(set(NAMES))
    variants = [propose(plan, books, closed, spec) for spec in SPEC["条件"]]
    data = dict(
        boundary=t,
        at=at,
        precommitted=sign,
        market=digest(receipt),
        minutes=digest(source),
        plan=KEY,
        script=digest(Path(__file__)),
        settings=STEPS,
        variants=variants,
        paper=True,
    )
    result = ROOT / str(t) / "tickets.json"
    if write and not result.exists():
        assert at <= time.time() < at + 900
        frozen(result, dict(**data, issued=time.time_ns() // 1000000))
    record = read(result)
    since = record.pop("issued")
    assert record == data and at * 1000 <= since < (at + 900) * 1000
    print("盘口意向", utc(at), digest(result))
    print(
        [
            (x["symbol"], x["side"], x["qty"], x["limit"], x["stop"], x["notional"])
            for x in variants[0]["orders"]
        ],
        variants[0]["excluded"],
    )
    return data, digest(result)


if __name__ == "__main__":
    instant = int(sys.argv[1])
    assert instant >= BASE
    decision(instant, True)
