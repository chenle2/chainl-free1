from __future__ import annotations
from decimal import Decimal as D
from .feedback import require

ZERO = D("0")


def amount(v):
    p = D(str(v))
    require(p.is_finite(), "金额必须有限")
    return p


def confirm_record(row):
    fills = row["fills"]
    if not fills:
        require(amount(row["net"]) == 0, "未成交状态存在损益")
        return ZERO, ZERO, ZERO
    qty = ZERO
    gross = ZERO
    pnl = ZERO
    fees = ZERO
    for f in fills:
        require(f["side"] in ("BUY", "SELL") and f["start"] <= f["end"], "成交回执无效")
        sign = 1 if f["side"] == "BUY" else -1
        units = amount(f["filled"])
        price = amount(f["price"])
        value = amount(f["quote"])
        require(min(units, price, value) > 0 and abs(units * price - value) < D(".000001"), "成交量价不匹配")
        qty += sign * units
        gross -= sign * value
        pnl += amount(f["pnl"])
        fees += amount(f["fee"])
    funding = amount(row["funding"])
    require(
        qty == 0 and abs(gross - pnl) < D(".00001") and pnl == amount(row["pnl"]), "成交与已结算现金流不一致"
    )
    require(fees == amount(row["fee"]) and pnl + funding - fees == amount(row["net"]), "净损益分项不一致")
    return pnl, fees, funding


def session(events, origin, through, signals):
    start = next(
        (r["time"] for r in events if r["kind"] == "发出" and r.get("intent", {}).get("type") == "LIMIT"),
        None,
    )
    require(start is not None and through > start, "没有可评价的成交窗口")
    finished = [v for v in events if v["time"] <= through]
    closed = []
    checks = []
    positions = {}
    last = None
    components = {"流程": ZERO, "信号": ZERO}
    total_fees = ZERO
    gross = ZERO
    rates = ZERO
    faults = 0
    pending = {}
    observed = ZERO
    for e in finished:
        kind = e["kind"]
        if kind == "入场意向":
            require(e["name"] not in pending, "同合约重复意向")
            pending[e["name"]] = e
        if kind == "已结算":
            price_pnl, fee, finance = confirm_record(e)
            purpose = e["purpose"]
            gain = amount(e["net"])
            require(purpose in components, "收益来源未登记")
            name = e.get("name")
            if name is None:
                require(not e["fills"] and len(pending) == 1, "无法对应成交合约")
                name = next(iter(pending))
            prior = pending.pop(name)
            require((prior["slot"] in signals) == (purpose == "信号"), "不能混用设备检查和交易信号")
            if e["fills"]:
                entry = e["fills"][0]
                qty = amount(entry["filled"])
                expected = amount(prior["status"]["ask" if entry["side"] == "BUY" else "bid"])
                difference = (amount(entry["price"]) - expected) * qty * (1 if entry["side"] == "BUY" else -1)
                require(entry["side"] == prior["side"] and amount(entry["quote"]) <= 6, "开仓超出授权")
                closed.append(
                    dict(
                        recorded=e["time"],
                        name=name,
                        purpose=purpose,
                        reason=e["reason"],
                        net=float(gain),
                        price=float(price_pnl),
                        cost=float(fee),
                        funding=float(finance),
                        lag=e["duration"],
                        entryImpact=float(difference),
                        quantity=float(qty),
                        entry=float(entry["price"]),
                        exit=float(amount(sum(amount(a["quote"]) for a in e["fills"][1:])) / qty),
                        first=entry["start"],
                        last=e["fills"][-1]["end"],
                    )
                )
            components[purpose] += gain
            gross += price_pnl
            total_fees += fee
            rates += finance
            positions.pop(name, None)
        if kind == "保护检查中止":
            faults += 1
        if kind == "持仓保护":
            require(e["name"] in pending and e["active"] == "NEW", "保护记录没有对应开仓")
            positions[e["name"]] = e
        if kind in (
            "本期意向",
            "信号拒绝",
            "放弃",
            "维持",
            "停止新增",
            "保护终态",
            "查单补全成交均价",
            "保护检查中止",
        ):
            checks.append(
                {k: e[k] for k in ("time", "kind", "name", "reason", "slot", "possible", "targets") if k in e}
            )
        if kind == "观察":
            last = e
            estimates = [amount(v["estimate"]) for v in e["positions"]]
            settled_amount = amount(origin) + sum(components.values())
            require(
                abs(settled_amount + sum(estimates, ZERO) - amount(e["equity"])) < D(".000001"),
                "账户估值与持仓明细不一致",
            )
            observed = sum(estimates, ZERO)
    value = sum(components.values())
    require(gross + rates - total_fees == value, "累计净收益未核对")
    if not positions:
        observed = ZERO
    valid = not pending or (
        last is not None
        and set(pending) == {x["name"] for x in last["positions"]}
        and through - last["time"] <= 30000
    )
    duration = D(through - start) / D(3600000)
    contributions = {k: float(v / duration) for k, v in components.items()}
    components = {k: float(v) for k, v in components.items()}
    net = value + observed if valid else None
    return dict(
        start=start,
        through=through,
        hours=float(duration),
        initial=float(origin),
        settled=float(value),
        net=float(net) if valid else None,
        nav=float(amount(origin) + net) if valid else None,
        perHour=float(net / duration) if valid else None,
        unrealized=float(observed) if valid else None,
        unrealizedRate=float(observed / duration) if valid else None,
        contributions=components,
        perHourParts=contributions,
        fee=float(total_fees),
        funding=float(rates),
        priceContribution=float(gross),
        openCount=len(pending),
        valid=valid,
        issues=faults,
        orders=closed,
        checks=checks,
    )
