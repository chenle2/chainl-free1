from __future__ import annotations

import math
from functools import lru_cache

from .attribution import exit_value, midpoint
from .book_receipt import validate
from .group_ledger import read
from .loss_attribution import books, entry_set
from .paper import executable
from .trader_view import ACTIONS, known_positions


HOUR = 3600


def liquidation_value(units, prices, cost):
    values = []
    for symbol, amount in units.items():
        marked, reserve = exit_value(amount, prices, symbol, cost)
        values.append(marked - reserve)
    return math.fsum(values)


@lru_cache(maxsize=128)
def prices_at(aligned, extra, scope, tick):
    if scope == "liquid":
        return entry_set(aligned, tick)
    file = extra / f"{tick}.json"
    if not file.exists():
        return None
    data = read(file)
    if data["boundary"] != tick:
        raise ValueError("成交快照时间错位")
    return data["entries"]


def adjust(units, key, selected, orders, cost, volume, tick):
    if key == "defer" or (key == "focus" and not selected):
        return units, 0.0, 0.0, 0, None
    if key not in ("half", "focus", "exit"):
        raise ValueError("不支持的调整方式")
    if not any(abs(v) > 1.0e-10 for v in units.values()):
        return None
    if not orders:
        return None
    remaining = units.copy()
    paid = 0.0
    fees = 0.0
    count = 0
    offsets = []
    for symbol, old in units.items():
        if abs(old) <= 1.0e-10 or (key == "focus" and symbol not in selected):
            continue
        if symbol not in orders:
            return None
        ticket = orders[symbol]
        stamp = ticket["time"]
        validate(ticket, tick, symbol, stamp)
        book = ticket["book"]
        if book["E"] < tick * 1000 or not tick * 1000 <= stamp < (tick + 120) * 1000:
            raise ValueError("模拟成交盘口晚于允许的时间范围")
        rule = ticket["rules"]
        raw = abs(old) * 0.5 if key != "exit" else 0.0
        size = round(math.floor(raw / rule["step"] + 1.0e-8) * rule["step"], 12)
        if size < rule["minimum"]:
            size = 0.0
        new = math.copysign(size, old)
        delta = new - old
        if abs(delta) + 1.0e-10 < rule["minimum"]:
            continue
        notional = abs(delta) * midpoint(book)
        params = cost
        if volume:
            slip = cost["slippage"] * (1 + math.sqrt(notional / max(1.0, volume[symbol] * 0.001)))
            params = dict(cost, slippage=slip)
        try:
            price = executable(book, delta, params)
        except ValueError as exc:
            if "深度不足" in str(exc):
                return None
            raise
        fee = abs(delta) * price * cost["commission"] / 1.0e4
        offsets.append((stamp - tick * 1000) / 1000.0)
        paid += delta * price + fee
        fees += fee
        remaining[symbol] = new
        count += 1
    if not count:
        return None
    return remaining, paid, fees, count, max(offsets)


def mark_option(details, opening, cost, notes, rates, since, until, folder, initial):
    selected, cash, fees, count, offset = details
    carry = initial
    draft = []
    for at in range(since, until, HOUR):
        if at > since:
            if str(at) not in rates:
                return None
            for name, stamp, percent, mark in rates[str(at)]:
                if name not in selected or abs(selected[name]) <= 1.0e-10:
                    continue
                if not at * 1000 <= stamp < (at + 60) * 1000 or mark is None or mark <= 0:
                    return None
                carry += selected[name] * mark * percent
        book = books(folder, at + HOUR)
        if any(abs(q) > 1.0e-10 and s not in book for s, q in selected.items()):
            if at + HOUR == until:
                return None
            draft.append(None)
            continue
        try:
            net = liquidation_value(selected, book, cost) - cash - opening - carry
        except ValueError as exc:
            if "深度不足" in str(exc):
                return None
            raise
        draft.append(net)
    return path_report(draft, notes, fees, count, offset, carry)


def path_report(series, reference, fees, count, offset, carry):
    peak = 0.0
    dd = 0.0
    for value in series:
        if value is None:
            continue
        peak = max(value, peak)
        dd = max(dd, peak - value)
    net = series[-1]
    return dict(
        net=net,
        delta=net - reference,
        drawdown=None if None in series else dd,
        fees=fees,
        orders=count,
        delay=offset,
        funding=carry,
        positive=max(net, 0.0),
        change_loss=min(net, 0.0) - min(reference, 0.0),
        foregone=max(reference, 0.0) - max(net, 0.0),
    )


def observed(rows, start, stop):
    values = [row for row in rows if start <= row["start"] and row["end"] <= stop]
    if not values or values[0]["start"] != start or values[-1]["end"] != stop:
        return None
    path = []
    net = 0.0
    for row in values:
        net += row["net"]
        if row["combined"]:
            path.append(None)
        path.append(net)
    if len(path) != (stop - start) // HOUR:
        raise ValueError("账户的完整评价时段有误")
    expenses = -math.fsum(row["parts"]["fee"] for row in values)
    funding = -math.fsum(row["parts"]["funding"] for row in values)
    return path_report(path, net, expenses, sum(row["trades"] for row in values), None, funding)


def outcomes(folder, aligned, extra, state, rows, plan, until, rates):
    spec = plan["scene"]
    start = spec["stamp"]
    recorded = observed(rows, start, until)
    if recorded is None:
        return None
    initial = next(v for v in rows if v["start"] == start)
    choices = {"scheduled": recorded}
    previous, _ = known_positions(state["trades"], state["positions"], start)
    signal = next(v for v in state["forecasts"] if v["boundary"] == start)
    allocation = signal.get("allocation") or {}
    volume = allocation.get("volume") if allocation.get("rate") else None
    cost = state["scenario"]["costs"]
    first = books(folder.parent, start)
    opening = liquidation_value(previous, first, cost)
    start_funding = math.fsum(
        math.fsum(r["amounts"].values()) for r in state["charges"] if r["time"] == start
    )
    entries = prices_at(aligned, extra, spec["scope"], start)
    for action in ACTIONS:
        if action == "scheduled" or (action == "focus" and not spec["vulnerable"]):
            continue
        changed = adjust(previous, action, spec["vulnerable"], entries, cost, volume, start)
        if changed is None:
            continue
        report = mark_option(
            changed, opening, cost, recorded["net"], rates, start, until, folder.parent, start_funding
        )
        if report is None:
            continue
        if action == "defer" and until - start == HOUR and initial["hold_net"] is not None:
            if not math.isclose(initial["hold_net"], report["net"], abs_tol=1.0e-6):
                raise ValueError("按原仓位推算的净收益与账本不符")
        if abs(report["delta"] - (report["change_loss"] - report["foregone"])) > 1.0e-6:
            raise ValueError("减亏和错失盈利分解有误")
        choices[action] = report
    return choices
