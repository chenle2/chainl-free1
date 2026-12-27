from __future__ import annotations

import argparse
import math
from pathlib import Path

from microstructure.watch import atomic_json
from .attribution import exit_value, midpoint
from .basket import utc
from .book_receipt import validate
from .group_ledger import read
from .live_table import write
from .loss_attribution import books
from .paper import executable
from .regime_observation import digest
from .trader_outcomes import HOUR, prices_at
from .trader_plans import relevant
from .trader_view import known_positions


class InsufficientData(Exception):
    pass


def midpoint_value(q, book, name, cost):
    nominal, reserve = exit_value(q, book, name, cost)
    return nominal - reserve


def verify_period(live, stamp):
    source = live / "proposals" / f"{stamp}.json"
    audit = read(live / "case-audits" / f"{stamp}.json")
    record = read(source)
    if not (
        record["mode"] == "事前记录"
        and record["boundary"] == stamp == audit["effective"]
        and record["issued_ms"] <= audit["verified_ms"] < stamp * 1000
        and digest(source) == audit["snapshot"]
    ):
        raise ValueError("该时点缺少有效的事前记录")
    return record["plans"]


def target_units(reference, prior, decrease, ticket, volume, budget, spare):
    symbol = ticket["symbol"]
    rule = ticket["rules"]
    price = midpoint(ticket["book"])
    lot = rule["step"]
    desired = reference * 0.5 if decrease else reference
    if abs(desired) > abs(prior) + 1.0e-8:
        capacity = min(spare + abs(prior) * price, budget)
        if volume:
            capacity = min(capacity, 0.245 * budget, 0.0025 * volume[symbol])
        desired = math.copysign(min(abs(desired), max(capacity, 0.0) / price), desired)
    result = math.copysign(round(math.floor(abs(desired) / lot + 1.0e-8) * lot, 12), desired)
    if abs(result) < rule["minimum"]:
        result = 0.0
    delta = round(result - prior, 12)
    if abs(delta) < rule["minimum"]:
        return prior, 0.0
    if abs(result) > abs(prior) and abs(delta) * price < rule["notional"]:
        return prior, 0.0
    return result, delta


def latency_matched_order(name, deal, when, size, cost, turnover):
    validate(deal, when, name, deal["time"])
    book = deal["book"]
    if not when * 1000 <= deal["time"] < (when + 120) * 1000 or book["E"] < when * 1000:
        raise InsufficientData("委托时点与盘口不符")
    if turnover:
        impact = math.sqrt(abs(size) * midpoint(book) / max(1.0, turnover[name] * 0.001))
        cost = dict(cost, slippage=cost["slippage"] * (1.0 + impact))
    try:
        price = executable(book, size, cost)
    except ValueError as e:
        raise InsufficientData(str(e)) from e
    return price, abs(size) * price * cost["commission"] / 1.0e4


def quote_for_positions(account, when, scope, live, aligned, gap, action):
    markets = prices_at(aligned, live / "post-depth", scope, when)
    if not markets:
        raise InsufficientData("没有补充成交盘口")
    opening, _ = known_positions(account["trades"], account["positions"], when)
    active = set(gap) | set(action)
    relevant = opening.copy()
    for name in active:
        if name not in markets:
            raise InsufficientData("缺少标的成交盘口")
    for trade in account["trades"]:
        if not when * 1000 <= trade["ts"] < (when + HOUR) * 1000:
            continue
        name = trade["symbol"]
        if name in active and trade["ts"] > markets[name]["time"]:
            raise InsufficientData("原账户该合约成交晚于备选盘口")
        if name in markets and trade["ts"] <= markets[name]["time"]:
            relevant[name] += trade["quantity"]
    if set(relevant) - set(markets):
        raise InsufficientData("汇总风险所需的报价不完整")
    return relevant, markets, active


def funding_adjustment(asset, when, paid):
    debit = 0.0
    for symbol, ms, rate, mark in paid[str(when)]:
        if symbol not in asset:
            continue
        if not when * 1000 <= ms < (when + 60) * 1000 or mark is None or mark <= 0.0:
            raise InsufficientData("当期资金费无法核算")
        debit += asset[symbol] * rate * mark
    return debit


def value_delta(new, old, quotes, cost):
    effect = 0.0
    for name, difference in new.items():
        if abs(difference) < 1.0e-10:
            continue
        if name not in quotes:
            raise InsufficientData("缺少持仓估值盘口")
        try:
            effect += midpoint_value(old[name] + difference, quotes, name, cost) - midpoint_value(
                old[name], quotes, name, cost
            )
        except ValueError as e:
            raise InsufficientData(str(e)) from e
    return effect


def path_for(uid, folder, account, live, aligned, settings, review, plans, paid, stop):
    costs = account["scenario"]["costs"]
    start = settings["start"]
    if set(settings["controls"][uid]) != set(plans[start][uid]["scene"]["vulnerable"]):
        raise ValueError("首轮合约选择与事前约定不符")
    segment = {r["start"]: r for r in review}
    basis = settings["capital"] + math.fsum(r["net"] for r in review if r["end"] <= start)
    cash = 0.0
    assets = {}
    fills = []
    movements = []
    baseline = 0.0
    previous = 0.0
    results = []
    prior_peak = basis
    control_peak = basis
    worst = 0.0
    control_worst = 0.0
    status = "已完成" if stop == settings["end"] else "观察中"
    stable = 0
    pending = 0
    try:
        for tick in range(start, stop + 1, HOUR):
            pre = books(folder.parent, tick)
            quantity, _ = known_positions(account["trades"], account["positions"], tick)
            if tick > start:
                if tick - HOUR not in segment or segment[tick - HOUR]["end"] != tick:
                    raise InsufficientData("结算区间不完整")
                actual = segment[tick - HOUR]["net"]
                baseline += actual
                edge = cash + value_delta(assets, quantity, pre, costs)
                gain = actual + edge - previous
                control_peak = max(control_peak, basis + baseline)
                prior_peak = max(prior_peak, basis + baseline + edge)
                worst = max(worst, 1.0 - (basis + baseline + edge) / prior_peak)
                control_worst = max(control_worst, 1.0 - (basis + baseline) / control_peak)
                results.append(
                    dict(
                        start=tick - HOUR,
                        end=tick,
                        old=actual,
                        new=gain,
                        change=edge - previous,
                        base=baseline,
                        candidate=baseline + edge,
                        edge=edge,
                    )
                )
                previous = edge
            if tick == settings["end"]:
                break
            forecast = plans[tick][uid]
            if forecast["scene"]["model"] != account["model"]:
                raise ValueError("对照模型与判断版本不同")
            names = forecast["scene"]["vulnerable"] if forecast["choice"] == "focus" else []
            if not assets and not names:
                continue
            positions, entries, affected = quote_for_positions(
                account, tick, forecast["scene"]["scope"], live, aligned, assets, names
            )
            charge = funding_adjustment(assets, tick, paid)
            cash -= charge
            current = basis + baseline + previous
            if current <= 0.0:
                raise InsufficientData("模拟净值耗尽")
            if set(quantity) - set(pre):
                raise InsufficientData("开盘持仓评估不完整")
            reference = next(x for x in account["forecasts"] if x["boundary"] == tick)
            alloc = reference.get("allocation") or {}
            turnover = alloc.get("volume") if alloc.get("rate") else None
            gross = math.fsum(abs(q + assets.get(k, 0.0)) * midpoint(pre[k]) for k, q in quantity.items())
            remaining = max(0.0, 0.98 * current - gross)
            changes = []
            for name in sorted(affected, key=lambda key: (entries[key]["time"], key)):
                base = positions[name]
                before = base + assets.get(name, 0.0)
                if abs(before) > 1.0e-8 and before * base < 0:
                    raise InsufficientData("原策略已经反向，需要同步成交记录")
                goal, delta = target_units(
                    base, before, name in names, entries[name], turnover, current, remaining
                )
                if abs(delta) > 1.0e-10:
                    px, fee = latency_matched_order(name, entries[name], tick, delta, costs, turnover)
                    cash -= delta * px + fee
                    if abs(goal) > abs(before):
                        remaining = max(0.0, remaining - (abs(goal) - abs(before)) * px - fee)
                    changes.append(
                        dict(
                            name=name,
                            actual=base,
                            before=before,
                            after=goal,
                            quantity=delta,
                            price=px,
                            fee=fee,
                            ts=entries[name]["time"],
                            time=tick,
                            kind="随信号减仓" if name in names else "恢复",
                        )
                    )
                elif name in names and abs(assets.get(name, 0.0)) > 1.0e-9:
                    stable += 1
                if abs(goal - base) < 1.0e-9:
                    assets.pop(name, None)
                else:
                    assets[name] = goal - base
                    if name not in names:
                        pending += 1
            fills.extend(changes)
            movements.append(
                dict(
                    time=tick,
                    charge=charge,
                    focus=names,
                    delta=assets.copy(),
                    paid=math.fsum(t["fee"] for t in changes),
                    orders=len(changes),
                )
            )
    except InsufficientData as issue:
        status = str(issue)
    count = len(results)
    if abs(math.fsum(r["change"] for r in results) - previous) > 1.0e-6:
        raise ValueError("累计差额无法核对")
    completed = [trade for trade in fills if trade["time"] < start + count * HOUR]
    return dict(
        uid=uid,
        initial=basis,
        hours=count,
        edge=previous,
        control=baseline,
        alternate=baseline + previous,
        stable=stable,
        limited=pending,
        completed=len(completed),
        orders=len(fills),
        fills=fills,
        events=movements,
        fees=math.fsum(order["fee"] for order in completed),
        positions=assets,
        prior_dd=control_worst,
        dd=worst,
        trace=results,
        status=status,
    )


def assemble(live, original, aligned, terms, charges, output):
    through = read(live / "diagnosis/index.json")["through"]
    settings = read(terms)
    start = settings["start"]
    stop = min(through, settings["end"])
    if (
        stop < start
        or settings["issued_ms"] >= start * 1000
        or digest(live / "proposals" / f"{start}.json") != settings["control_hash"]
    ):
        raise ValueError("观察期与事前登记不对应")
    inputs = read(charges)
    if inputs["first"] > start or inputs["end"] < stop:
        raise ValueError("缺少结算数据")
    packets = {k: verify_period(live, k) for k in range(start, min(stop + HOUR, settings["end"]), HOUR)}
    registry = relevant(live, original, aligned)
    aggregate = []
    rows = []
    history = []
    events = []
    for uid in sorted(settings["controls"]):
        folder, account, _ = registry[uid]
        series = read(live / "diagnosis" / (uid + ".json"))
        if series["through"] != through:
            raise ValueError("账户结算范围已变化")
        result = path_for(
            uid, folder, account, live, aligned, settings, series["rows"], packets, inputs["paid"], stop
        )
        aggregate.append(result)
        rows.append(
            [
                uid,
                result["status"],
                result["hours"],
                result["initial"],
                result["control"],
                result["alternate"],
                result["edge"],
                result["stable"],
                result["limited"],
                result["completed"],
                result["fees"],
                result["prior_dd"] * 100,
                result["dd"] * 100,
            ]
        )
        for row in result["trace"]:
            history.append(
                [uid, utc(row["start"]), utc(row["end"]), row["old"], row["new"], row["change"], row["edge"]]
            )
        for v in result["fills"]:
            events.append(
                [
                    uid,
                    utc(v["time"]),
                    v["kind"],
                    v["name"],
                    v["actual"],
                    v["before"],
                    v["after"],
                    v["quantity"],
                    v["price"],
                    v["fee"],
                    v["ts"],
                ]
            )
    hours = (stop - start) // HOUR
    eligible = [r for r in aggregate if r["hours"] == hours]
    extra = math.fsum(r["edge"] for r in eligible) / (len(eligible) * hours) if hours and eligible else None
    combined = dict(
        start=start,
        through=stop,
        finish=settings["end"],
        hours=hours,
        eligible=len(eligible),
        plans=len(rows),
        advantage=extra,
        results=aggregate,
        definition=digest(terms),
    )
    output.mkdir(exist_ok=True, parents=True)
    write(
        output / "results.csv",
        [
            "账户",
            "状态",
            "可用时长",
            "首段期初净值",
            "原净收益",
            "调整后净收益",
            "差异",
            "避免重复减仓次数",
            "恢复受限次数",
            "已结算调整笔数",
            "调整手续费",
            "原回撤%",
            "新回撤%",
        ],
        rows,
    )
    write(
        output / "periods.csv",
        ["账户", "开始 UTC", "结束 UTC", "原净收益", "新净收益", "增量", "累计差额"],
        history,
    )
    write(
        output / "changes.csv",
        [
            "账户",
            "生效 UTC",
            "动作",
            "合约",
            "对照数量",
            "调整前数量",
            "调整后数量",
            "交易数量",
            "价位",
            "手续费",
            "成交毫秒",
        ],
        events,
    )
    atomic_json(output / "index.json", combined)
    print(utc(stop), hours, len(eligible), len(aggregate), len(events), extra)
    return combined


def main():
    cli = argparse.ArgumentParser()
    for key in ("live", "original", "aligned", "terms", "charges", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    a = cli.parse_args()
    assemble(a.live, a.original, a.aligned, a.terms, a.charges, a.output)


if __name__ == "__main__":
    main()
