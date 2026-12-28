from __future__ import annotations
from decimal import Decimal as D
from pilot_order_policy import number, down, up, ZERO, BPS
from pilot_confirm_ticket import STEPS, ideal, price_order
from sim.paper import executable

FEE = number(STEPS["cost"]) / BPS
SLIP = number(STEPS["slip"]) / BPS
CUT = D(".06")
DRIFT = number(STEPS["move"]) / BPS


def screen(plan, account):
    info = plan["data"]
    query = set(account["positions"])
    survivors = {}
    skipped = []
    rules = info["rules"]["perp"]["rules"]
    for sym, w, flag in zip(info["universe"], info["scores"], info["warning"], strict=True):
        weight = number(w)
        if abs(weight) < D(".005"):
            continue
        if flag and weight < 0:
            skipped.append([sym, "快速下跌风险"])
            continue
        terms = rules.get(sym)
        if not terms:
            skipped.append([sym, "合约不可用"])
            continue
        budget = D("23.52") * abs(weight)
        if budget < number(terms["notional"]):
            skipped.append([sym, "最高目标低于最小金额"])
            continue
        survivors[sym] = (weight, terms)
        query.add(sym)
    return sorted(query), survivors, skipped


def eligibility(plan, account, bars):
    names, requests, skipped = screen(plan, account)
    if sorted(bars) != names:
        raise ValueError("已完成分钟资料缺失")
    choices = []
    for sym, (weight, terms) in requests.items():
        quote = bars[sym]
        order, reason = ideal(sym, weight, number(quote["perp"][-1, 3]), number(quote["mark"][-1, 3]), terms)
        if reason:
            skipped.append([sym, reason])
        else:
            choices.append(order)
    choices.sort(key=lambda r: (-round(abs(number(r["weight"])), 10), r["symbol"]))
    return choices[:2], skipped


def current_risk(account, now, bars, dues, targets, books):
    current = account["positions"]
    balance = number(account["cash"])
    held = []
    blocked = []
    if account["issues"] or account["frozen"]:
        blocked.append("原账本存在未决事项或已经停机")
    for name, tick, rate, price in dues:
        if int(tick) // 1000 < now - 900 or int(tick) // 1000 >= now:
            raise ValueError("资金费时点异常")
        if name in current:
            balance -= number(current[name]["qty"]) * number(rate) * number(price)
    cutoff = number(account["original"]) - D(".80")
    loss = ZERO
    nominal = ZERO
    equity = balance
    by_name = {x["symbol"]: x["side"] for x in targets}
    for name, position in current.items():
        qty = number(position["qty"])
        entry = number(position["entry"])
        stop = number(position["stop"])
        gross = abs(qty) * abs(entry - stop) + abs(qty) * stop * (FEE + SLIP)
        loss += gross
        reason = position["reason"]
        values = bars[name]["mark"]
        if qty > 0 and number(values[:, 2].min()) <= stop or qty < 0 and number(values[:, 1].max()) >= stop:
            reason = "复查期间触发保护"
        if qty * by_name.get(name, 0) <= 0 and not reason:
            reason = "目标退出"
        if reason:
            blocked.append(name + " " + reason)
        held.append(
            dict(
                name=name,
                qty=str(qty),
                entry=str(entry),
                stop=str(stop),
                status=reason or "维持原仓",
                risk=str(gross),
            )
        )
        if name not in books:
            blocked.append(name + " 缺少有效盘口")
            continue
        raw = books[name]["book"]
        mid = (number(raw["bids"][0][0]) + number(raw["asks"][0][0])) / 2
        nominal += abs(qty) * mid
        try:
            price = number(executable(raw, -float(qty), dict(commission=7.5, spread=4.0, slippage=2.0)))
        except ValueError:
            blocked.append(name + " 可见数量不足")
            continue
        equity += qty * (price - entry) - abs(qty) * price * FEE
        if qty * (mid - stop) <= 0:
            blocked.append(name + " 盘口触及保护区间")
    low = equity
    for i in range(15):
        value = balance
        for name, p in current.items():
            qty = number(p["qty"])
            close = number(bars[name]["mark"][i, 3])
            value += qty * (close - number(p["entry"])) - abs(qty) * close * (FEE + D(".0004"))
        low = min(low, value)
    if min(low, equity) <= cutoff:
        blocked.append("日损停止")
    return dict(
        held=held,
        blocked=blocked,
        exposure=str(nominal),
        cash=str(balance),
        nav=str(equity) if not blocked else None,
        loss=str(loss),
        budget=str(max(ZERO, min(D(".80"), balance - cutoff) - loss)),
    )


def guarded_order(row, tape, terms, remaining):
    side = row["side"]
    ref = number(row["reference"]) * (1 + DRIFT)
    tick = number(row["tick"])
    step = number(row["step"])
    at_stop = ref * (1 - side * CUT)
    per_unit = ref * (CUT + FEE) + at_stop * (SLIP + FEE) + max(tick / 2, at_stop * D(".0002"))
    qty = down(min(2 * number(row["qty"]), remaining / per_unit), step)
    if qty < number(terms["minimum"]) or qty > number(terms["maximum"]):
        return None, "剩余保护额度不足"
    limit = number(row["limit"])
    if min(number(row["reference"]), limit, number(row["mark"])) * qty < number(row["minimum"]):
        return None, "可用额度低于下单门槛"
    book = tape["book"]
    bid = number(book["bids"][0][0])
    ask = number(book["asks"][0][0])
    if not 0 < bid < ask:
        raise ValueError("盘口无效")
    mid = (bid + ask) / 2
    spread = (ask - bid) * BPS / mid
    if spread > number(STEPS["max_spread"]):
        return None, "买卖价差超限"
    pending = qty
    total = ZERO
    amount = ZERO
    for price, volume in book["asks" if side > 0 else "bids"]:
        if side * (number(price) - limit) > 0:
            break
        total += number(volume)
        filled = min(pending, number(volume))
        amount += filled * number(price)
        pending -= filled
    if pending or total < qty * number(STEPS["depth_multiple"]):
        return None, "限价范围内可见数量不足"
    px = amount / qty * (1 + side * SLIP)
    if (px - limit) * side > 0 or px > ref or qty * px > 12:
        return None, "价格或金额越界"
    if qty * min(px, mid) < number(row["minimum"]):
        return None, "成交金额不足"
    stop = (up if side > 0 else down)(px * (1 - side * CUT), tick)
    if min((px - stop) * side, (number(row["mark"]) - stop) * side) <= 0:
        return None, "保护触发价异常"
    risk = qty * (abs(px - stop) + px * FEE + stop * (SLIP + FEE) + max(tick / 2, stop * D(".0002")))
    if risk > remaining:
        raise ValueError("超过日损余量")
    return dict(
        row,
        qty=str(qty),
        entry=str(px),
        stop=str(stop),
        fee=str(px * qty * FEE),
        notional=str(px * qty),
        loss_at_stop=str(risk),
        spread_bps=str(spread),
        visible=str(total),
        snapshot=tape["received"],
        exchange=tape["event"],
    ), None


def allocate(scale, targets, terms, books, state):
    held = {p["name"] for p in state["held"]}
    blocked = list(state["blocked"])
    allowed = number(state["budget"])
    reserved = number(state["exposure"])
    proposals = []
    reasons = []
    if not blocked:
        for r in targets:
            name = r["symbol"]
            if name in held:
                reasons.append([name, "原有仓位不加仓"])
                continue
            tape = books.get(name)
            if not tape:
                reasons.append([name, "盘口不可用"])
                continue
            if scale == 1:
                order, reason = price_order(r, tape, CUT)
            elif scale == 2:
                order, reason = guarded_order(r, tape, terms[name], allowed)
            else:
                raise ValueError("对照档位未登记")
            if reason:
                reasons.append([name, reason])
                continue
            risk = number(order["loss_at_stop"])
            total = reserved + number(order["notional"])
            if total > min(12 * scale, number(state["cash"]) * D(".65")) or len(held) + len(proposals) >= 2:
                reasons.append([name, "持仓额度不足"])
                continue
            if risk > allowed:
                reasons.append([name, "当日剩余保护额度不足"])
                continue
            allowed -= risk
            reserved = total
            proposals.append(order)
    return dict(
        scale=scale,
        orders=proposals,
        skipped=reasons,
        remaining=str(allowed),
        nominal=str(reserved),
        blocked=blocked,
    )


def decision(plan, account, bars, dues, books):
    targets, skip = eligibility(plan, account, bars)
    at = plan["action"]
    terms = plan["data"]["rules"]["perp"]["rules"]
    current = current_risk(account, at, bars, dues, targets, books)
    profiles = [allocate(scale, targets, terms, books, current) for scale in (1, 2)]
    empty = dict(positions={}, cash=80.0, original=80.0, issues=[], frozen=False)
    scenario = current_risk(empty, at, bars, dues, targets, books)
    fresh = [allocate(scale, targets, terms, books, scenario) for scale in (1, 2)]
    return dict(current=current, profiles=profiles, fresh=fresh, targets=targets, skips=skip)
