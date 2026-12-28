from __future__ import annotations
import time
from dataclasses import dataclass
from decimal import Decimal as D
from .demo_execution import ORDER, PROTECT, TERMINAL, CUT, Declined, Uncertain, absolute, other, round_units
from .demo_preflight import decimal, require, stamp

RATE = D(".00075")
SLIP = D(".0002")
DRIFT = D(".0025")
DEPTH = D(5)
ZERO = D(0)
PROBE = 1798430400
RECHECK = 1798434000


def token(slot, name):
    require(name in ("AKEUSDT", "ENAUSDT"), "交易范围不符")
    return "cp80-" + str(slot) + "-" + name[0].lower()


def signed_qty(side, quantity):
    return quantity if side == "BUY" else -quantity


def stop_at(side, price, tick):
    sign = signed_qty(side, D(1))
    return round_units(price * (1 - sign * CUT), tick, side == "BUY")


def reserve(side, qty, price, tick):
    level = stop_at(side, price, tick)
    return qty * (abs(price - level) + price * RATE + level * (RATE + SLIP))


@dataclass(frozen=True)
class Contract:
    name: str
    tick: D
    step: D
    minimum: D
    floor: D
    maximum: D

    def load_size(self, amount):
        return round_units(amount, self.step, False)


def market(api, name):
    require(name in api.terms.symbols, "不在本次验证名单")
    result = api.venue.public("/fapi/v1/exchangeInfo", {})
    item = next(x for x in result["symbols"] if x["symbol"] == name)
    require(
        item.get("contractType") == "PERPETUAL"
        and item["status"] == "TRADING"
        and item["quoteAsset"] == "USDT"
        and "IOC" in item["timeInForce"],
        "模拟市场条件不满足",
    )
    a = {v["filterType"]: v for v in item["filters"]}
    base = a["LOT_SIZE"]
    other_lot = a["MARKET_LOT_SIZE"]
    step = decimal(base["stepSize"])
    require(step == decimal(other_lot["stepSize"]), "开平仓步长不一致")
    return Contract(
        name,
        decimal(a["PRICE_FILTER"]["tickSize"]),
        step,
        max(decimal(base["minQty"]), decimal(other_lot["minQty"])),
        decimal(a["MIN_NOTIONAL"]["notional"]),
        min(decimal(base["maxQty"]), decimal(other_lot["maxQty"])),
    )


def budget(api):
    active = api.history.active()
    realized = ZERO
    gross = ZERO
    worst = ZERO
    for row in api.history.rows:
        if row["kind"] == "已结算":
            realized += decimal(row["net"])
        if row["kind"] == "持仓保护" and row["tag"] in active:
            gross += decimal(row["gross"])
            worst += decimal(row["risk"])
    return min(api.terms.daily, api.terms.daily + realized) - worst, api.terms.total - gross


def verify_quote(book, mark, side, symbol, now):
    require(book["symbol"] == mark["symbol"] == symbol and side in ("BUY", "SELL"), "行情与意向不匹配")
    bid = decimal(book["bidPrice"])
    ask = decimal(book["askPrice"])
    index = decimal(mark["markPrice"])
    require(0 < bid < ask and index > 0, "报价不可用")
    require(
        -500 <= now - int(book["time"]) <= 2500 and -500 <= now - int(mark["time"]) <= 6500,
        "模拟盘价格超过时限",
    )
    require((ask - bid) * 2 / (bid + ask) <= D(".002"), "模拟盘买卖价差过宽")
    price = ask if side == "BUY" else bid
    require(abs(price / index - 1) <= D(".005"), "成交方向报价偏离标记价格")
    return price, index, decimal(book["askQty" if side == "BUY" else "bidQty"])


def build(api, contract, side, slot, intent):
    name = contract.name
    room, nominal = budget(api)
    require(room > 0 and nominal >= contract.floor, "没有可用风险额度")
    api.sync()
    mark = api.venue.public("/fapi/v1/premiumIndex", dict(symbol=name))
    book = api.venue.public("/fapi/v1/ticker/bookTicker", dict(symbol=name))
    now = stamp() + api.venue.offset
    bid = decimal(book["bidPrice"])
    ask = decimal(book["askPrice"])
    if ask > bid > 0 and book["symbol"] == mark["symbol"] == name:
        api.history.write(
            "委托前行情",
            slot=slot,
            name=name,
            side=side,
            status=dict(
                bid=absolute(bid),
                ask=absolute(ask),
                spreadBps=absolute((ask - bid) * 20000 / (ask + bid)),
                ageMs=now - int(book["time"]),
                mark=absolute(decimal(mark["markPrice"])),
                visible=book["askQty" if side == "BUY" else "bidQty"],
            ),
        )
    price, index, visible = verify_quote(book, mark, side, name, now)
    sign = signed_qty(side, D(1))
    ceiling = price * (1 + DRIFT)
    if slot in (PROBE, RECHECK):
        require(intent is None and name == "ENAUSDT" and side == "BUY", "启动验证仅允许一笔 ENA 试单")
        qty = contract.load_size(D("5.35") / ceiling)
        bound = price * (1 + sign * D(".001"))
    else:
        require(slot in api.terms.windows and slot * 1000 <= stamp() < (slot + 60) * 1000, "意向过期")
        require(intent["symbol"] == name and int(intent["side"]) == int(sign), "目标方向不符")
        ref = decimal(intent["reference"])
        require(
            abs(price / ref - 1) <= DRIFT and abs(index / ref - 1) <= D(".005"),
            "模拟盘口与原信号价格相差过大",
        )
        qty = contract.load_size(min(decimal(intent["qty"]), D("5.85") / ceiling))
        bound = decimal(intent["limit"])
    limit = round_units(bound, contract.tick, side == "SELL")
    exposure = qty * max(price, limit, index, ceiling)
    require(
        contract.minimum <= qty <= contract.maximum
        and contract.floor * D("1.0002") <= qty * min(price, limit, index),
        "低于最小交易金额",
    )
    require(
        exposure <= min(nominal, api.terms.limit) and visible >= qty * DEPTH and (price - limit) * sign <= 0,
        "委托不满足报价、可见数量或名义金额条件",
    )
    loss = reserve(side, qty, max(ceiling, limit), contract.tick)
    require(loss <= room, "预计亏损超过余额")
    ident = token(slot, name)
    order = dict(
        symbol=name,
        side=side,
        positionSide="BOTH",
        type="LIMIT",
        timeInForce="IOC",
        price=absolute(limit),
        quantity=absolute(qty),
        newClientOrderId=ident + "-o0",
        newOrderRespType="RESULT",
    )
    return order, dict(
        at=now,
        quote=int(book["time"]),
        risk=absolute(loss),
        available=absolute(room),
        bid=absolute(decimal(book["bidPrice"])),
        ask=absolute(decimal(book["askPrice"])),
        mark=absolute(index),
    )


def terminal(api, name, ident):
    for delay in (0.0, 0.25, 0.55, 1.2, 2.0):
        if delay:
            time.sleep(delay)
        try:
            r = api.read(ORDER, symbol=name, origClientOrderId=ident)
        except Declined as err:
            if err.code == -2013:
                continue
            raise
        require(r["clientOrderId"] == ident and r["symbol"] == name, "交易所订单不匹配")
        if r["status"] in TERMINAL:
            if ident in api.history.pending():
                api.history.write("复核已生效", request=ident, status=r["status"])
            return r
    raise Uncertain("订单终态不明，保留未决记录")


def send_order(api, params):
    ident = params["newClientOrderId"]
    try:
        data = api.call("POST", ORDER, params, ident)
    except Uncertain:
        return terminal(api, params["symbol"], ident)
    if (
        data.get("clientOrderId") == ident
        and data.get("symbol") == params["symbol"]
        and data.get("status") in TERMINAL
        and "executedQty" in data
    ):
        return data
    return terminal(api, params["symbol"], ident)


def active_stop(api, name, tag, qty, stop, side):
    ident = tag + "-s0"
    orders = api.working(name)
    require(not orders[0] and len(orders[1]) == 1, "保护与普通委托数量不匹配")
    raw = orders[1][0]
    require(raw.get("clientAlgoId") == ident and raw["symbol"] == name, "存在不属于本次操作的条件单")
    r = api.read(PROTECT, clientAlgoId=ident)
    require(
        r.get("clientAlgoId") == ident
        and r["symbol"] == name
        and r["algoStatus"] == "NEW"
        and r.get("orderType", r.get("type")) == "STOP_MARKET"
        and r["side"] == other(side),
        "保护单状态不匹配",
    )
    require(
        r["workingType"] == "MARK_PRICE"
        and str(r["reduceOnly"]).lower() == "true"
        and decimal(r["quantity"]) == qty
        and decimal(r["triggerPrice"]) == stop,
        "保护价格或数量不符",
    )
    if ident in api.history.pending():
        api.history.write("复核已生效", request=ident, status="NEW")
    return r


def receipt_price(entry, tick):
    quantity = decimal(entry["executedQty"])
    require(quantity > 0, "未成交，不能计算均价")
    reported = decimal(entry.get("avgPrice") or 0)
    amount = decimal(entry.get("cumQuote") or 0)
    if amount <= 0:
        return reported
    derived = amount / quantity
    require(reported == 0 or abs(reported - derived) <= tick, "成交均价与交易金额不一致")
    return derived


def filled_price(api, entry, contract, tag):
    receipt = receipt_price(entry, contract.tick)
    if receipt > 0:
        return receipt
    result = terminal(api, contract.name, tag + "-o0")
    require(
        result["orderId"] == entry["orderId"]
        and result["side"] == entry["side"]
        and decimal(result["executedQty"]) == decimal(entry["executedQty"]),
        "后续查单与初始回执不符",
    )
    price = receipt_price(result, contract.tick)
    if price <= 0:
        price = decimal(collect(api, contract.name, result)["price"])
    api.history.write("查单补全成交均价", tag=tag, price=absolute(price))
    return price


def protect(api, contract, entry, tag):
    name = contract.name
    side = entry["side"]
    qty = decimal(entry["executedQty"])
    price = filled_price(api, entry, contract, tag)
    require(qty > 0 and price > 0 and qty * price <= api.terms.limit, "成交金额或数量异常")
    stop = stop_at(side, price, contract.tick)
    ident = tag + "-s0"
    params = dict(
        symbol=name,
        side=other(side),
        positionSide="BOTH",
        type="STOP_MARKET",
        algoType="CONDITIONAL",
        workingType="MARK_PRICE",
        quantity=absolute(qty),
        triggerPrice=absolute(stop),
        reduceOnly="true",
        clientAlgoId=ident,
    )
    try:
        api.call("POST", PROTECT, params, ident)
    except Uncertain:
        pass
    row = active_stop(api, name, tag, qty, stop, side)
    require(api.position(name) == signed_qty(side, qty), "成交和净持仓不匹配")
    risk = reserve(side, qty, price, contract.tick)
    require(risk <= budget(api)[0], "实得持仓超过剩余风险")
    api.history.write(
        "持仓保护",
        tag=tag,
        name=name,
        side=side,
        quantity=absolute(qty),
        price=absolute(price),
        stop=absolute(stop),
        risk=absolute(risk),
        gross=absolute(qty * price),
        order=int(entry["orderId"]),
        algo=int(row["algoId"]),
        active=row["algoStatus"],
    )
    return stop


def remove_own_stop(api, name, tag):
    ident = tag + "-s0"
    require(api.position(name) == 0, "持仓未归零，保留保护单")
    regular, algo = api.working(name)
    require(not regular, "存在其他挂单")
    owned = [r for r in algo if r["clientAlgoId"] == ident and r["symbol"] == name]
    if owned:
        require(len(owned) == 1 and api.history.sent(ident), "保护单未经登记")
        key = ident + "-cancel"
        if not api.history.sent(key):
            try:
                api.call("DELETE", PROTECT, dict(clientAlgoId=ident), key)
            except (Declined, Uncertain):
                pass
        regular, algo = api.working(name)
        if not any(v["clientAlgoId"] == ident for v in algo) and key in api.history.pending():
            api.history.write("复核已生效", request=key, status="closed")
    require(not regular and not algo, "仍有未结委托，保留复查")


def flatten(api, name, tag, entry):
    qty = decimal(entry["executedQty"])
    side = entry["side"]
    for seq in range(3):
        key = tag + "-x" + str(seq)
        if api.history.sent(key):
            terminal(api, name, key)
            continue
        pos = api.position(name)
        if pos == 0:
            break
        require(pos * signed_qty(side, qty) > 0 and abs(pos) <= qty, "持仓发生外部变动，拒绝扩大或反转")
        order = dict(
            symbol=name,
            side=other(side),
            positionSide="BOTH",
            type="MARKET",
            quantity=absolute(abs(pos)),
            reduceOnly="true",
            newClientOrderId=key,
            newOrderRespType="RESULT",
        )
        result = send_order(api, order)
        require(
            result["side"] == other(side) and str(result["reduceOnly"]).lower() == "true",
            "交易所返回未确认只减仓",
        )
        if decimal(result["executedQty"]) == abs(pos):
            break
    for _ in range(4):
        if api.position(name) == 0:
            break
        time.sleep(0.4)
    remove_own_stop(api, name, tag)
    api.flat(name)


def collect(api, name, order):
    n = int(order["orderId"])
    qty = decimal(order["executedQty"])
    for k in range(4):
        rows = api.read("/fapi/v1/userTrades", symbol=name, orderId=n, limit=1000)
        if rows and sum(decimal(v["qty"]) for v in rows) == qty:
            break
        if k == 3:
            raise Uncertain("成交尚未完整同步")
        time.sleep(0.5)
    require(
        len({x["id"] for x in rows}) == len(rows)
        and all(
            int(x["orderId"]) == n
            and x["symbol"] == name
            and x["side"] == order["side"]
            and x["commissionAsset"] == "USDT"
            for x in rows
        ),
        "成交回报不匹配",
    )
    cost = sum(decimal(v["commission"]) for v in rows)
    pnl = sum(decimal(v["realizedPnl"]) for v in rows)
    value = sum(decimal(v["quoteQty"]) for v in rows)
    return dict(
        id=n,
        side=order["side"],
        filled=absolute(qty),
        price=absolute(value / qty),
        quote=absolute(value),
        fee=absolute(cost),
        pnl=absolute(pnl),
        start=min(v["time"] for v in rows),
        end=max(v["time"] for v in rows),
        fills=len(rows),
    )


def settle(api, tag, reason):
    h = api.history
    event = next(v for v in h.rows if v["kind"] == "入场意向" and v["tag"] == tag)
    name = event["name"]
    require(tag in h.active() and h.sent(tag + "-o0"), "没有登记的本次意向")
    entry = terminal(api, name, tag + "-o0")
    if decimal(entry["executedQty"]) == 0:
        api.flat(name)
        h.write("已结算", tag=tag, net="0", reason="未成交", fills=[])
        return
    flatten(api, name, tag, entry)
    fills = [collect(api, name, entry)]
    for k in range(3):
        key = tag + "-x" + str(k)
        if not h.sent(key):
            continue
        row = terminal(api, name, key)
        if decimal(row["executedQty"]) > 0:
            fills.append(collect(api, name, row))
    algo = tag + "-s0"
    if any(r["kind"] == "确认" and r["request"] == algo for r in h.rows) or any(
        r["kind"] == "持仓保护" and r["tag"] == tag for r in h.rows
    ):
        stop = api.read(PROTECT, clientAlgoId=algo)
        require(stop["symbol"] == name and stop["clientAlgoId"] == algo, "条件单归属不符")
        ident = int(stop.get("actualOrderId") or 0)
        if ident > 0 and ident not in {f["id"] for f in fills}:
            matched = api.read(ORDER, symbol=name, orderId=ident)
            require(matched["symbol"] == name and matched["status"] in TERMINAL, "保护单成交终态不明")
            if decimal(matched["executedQty"]) > 0:
                fills.append(collect(api, name, matched))
        h.write("保护终态", tag=tag, status=stop["algoStatus"])
    require(sum(signed_qty(v["side"], decimal(v["filled"])) for v in fills) == 0, "成交后净持仓未平")
    fees = sum(decimal(v["fee"]) for v in fills)
    realized = sum(decimal(v["pnl"]) for v in fills)
    gross = -sum(signed_qty(v["side"], decimal(v["quote"])) for v in fills)
    require(abs(gross - realized) < D(".00001"), "成交现金流与交易所已实现损益不一致")
    begin = min(x["start"] for x in fills)
    end = max(x["end"] for x in fills)
    rates = api.read(
        "/fapi/v1/income", symbol=name, incomeType="FUNDING_FEE", startTime=begin, endTime=max(begin + 1, end)
    )
    require(
        all(v["symbol"] == name and v["incomeType"] == "FUNDING_FEE" and v["asset"] == "USDT" for v in rates),
        "资金费回报异常",
    )
    funding = sum((decimal(v["income"]) for v in rates), ZERO)
    net = realized + funding - fees
    api.flat(name)
    h.write(
        "已结算",
        tag=tag,
        name=name,
        reason=reason,
        net=absolute(net),
        pnl=absolute(realized),
        fee=absolute(fees),
        funding=absolute(funding),
        duration=end - begin,
        fills=fills,
    )


def place(api, contract, side, slot, intent):
    history = api.history
    require(not history.pending(), "存在未决操作，禁止新增")
    name = contract.name
    tag = token(slot, name)
    require(not any(v.get("tag") == tag for v in history.rows), "本次机会已处理，不重复开仓")
    require(not any(s.endswith(tag[-2:]) for s in history.active()), "同合约禁止加仓")
    if slot in (PROBE, RECHECK):
        require(
            not history.active() and not any(r["kind"] == "持仓保护" for r in history.rows),
            "启动验证已经执行",
        )
        previous = [r for r in history.rows if r["kind"] == "入场意向"]
        if slot == PROBE:
            require(not previous, "启动测试已经执行")
        else:
            require(
                len(previous) == 1
                and previous[0]["tag"] == token(PROBE, "ENAUSDT")
                and any(
                    r["kind"] == "已结算"
                    and r["tag"] == previous[0]["tag"]
                    and r["reason"] == "保护异常主动退出"
                    for r in history.rows
                ),
                "不符合本次复核条件",
            )
    else:
        require(
            any(v["kind"] == "已结算" and v["reason"] == "往返检查" and v["fills"] for v in history.rows),
            "先完成往返检验",
        )
    require(api.config(name) == dict(isolated=True, leverage=1), "开仓前的逐仓设置不符")
    api.flat(name)
    order, status = build(api, contract, side, slot, intent)
    if intent is not None:
        require(
            stamp() - min(int(intent["snapshot"]), int(intent["exchange"])) <= 2500,
            "下单前原始盘口已过期",
        )
    require(
        stamp() + api.venue.offset - status["quote"] <= 2500 and stamp() // 1000 < api.terms.finish - 20,
        "开仓已超时",
    )
    history.write("入场意向", tag=tag, name=name, side=side, slot=slot, status=status)
    try:
        entry = send_order(api, order)
    except Declined:
        if any(v["kind"] == "拒绝" and v["request"] == tag + "-o0" for v in history.rows):
            api.flat(name)
            history.write("已结算", tag=tag, name=name, reason="交易所拒绝", net="0", fills=[])
        raise
    if decimal(entry["executedQty"]) == 0:
        settle(api, tag, "未成交")
        return
    try:
        require(
            entry["side"] == side and decimal(entry["executedQty"]) <= decimal(order["quantity"]),
            "方向或数量不符",
        )
        protect(api, contract, entry, tag)
    except Exception as error:
        history.write("保护检查中止", tag=tag, kindName=type(error).__name__)
        settle(api, tag, "保护异常主动退出")
        raise
    if slot in (PROBE, RECHECK):
        settle(api, tag, "往返检查")


def report(api):
    rows = api.history.rows
    data = []
    total = ZERO
    for r in rows:
        if r["kind"] not in ("已结算", "持仓保护", "保护检查中止", "保护终态", "放弃", "信号拒绝"):
            continue
        clean = {
            k: r[k]
            for k in (
                "time",
                "kind",
                "name",
                "side",
                "quantity",
                "price",
                "stop",
                "risk",
                "gross",
                "active",
                "reason",
                "net",
                "pnl",
                "fee",
                "funding",
                "duration",
                "status",
            )
            if k in r
        }
        if r["kind"] == "已结算":
            total += decimal(r["net"])
            clean["fills"] = [
                {k: v[k] for k in ("side", "filled", "price", "quote", "fee", "pnl", "start", "end")}
                for v in r["fills"]
            ]
        data.append(clean)
    return dict(
        paper=True,
        net=absolute(total),
        settled=absolute(api.terms.original + total),
        pending=len(api.history.pending()),
        active=len(api.history.active()),
        events=data,
    )


def roundtrip(api, slot):
    require(slot in (PROBE, RECHECK), "未登记的测试批次")
    require(stamp() // 1000 < api.terms.finish - 60, "已超过试单截止时刻")
    pre = api.portfolio()
    require(
        all(
            v["isolated"]
            and v["leverage"] == 1
            and decimal(v["position"]) == 0
            and v["pending"] == 0
            and v["protection"] == 0
            for v in pre.values()
        ),
        "试单前核对未通过",
    )
    chosen = market(api, "ENAUSDT")
    place(api, chosen, "BUY", slot, None)
    result = report(api)
    require(not result["pending"] and not result["active"], "仍需核对未结事项")
    return dict(result=result, after=api.portfolio())
