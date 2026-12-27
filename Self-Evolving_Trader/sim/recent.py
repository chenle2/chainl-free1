from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json
import math

from .valuation_intervals import HOUR, intervals, totals


def transactions(state, start, through):
    initial = defaultdict(list)
    fills = []
    for trade in state["trades"]:
        ms = trade["ts"]
        if ms >= through * 1000:
            continue
        symbol = trade["symbol"]
        if symbol not in state["positions"]:
            raise ValueError("未知持仓")
        q = trade["quantity"]
        if ms < start * 1000:
            initial[symbol].append(q)
            continue
        price, fee = trade["price"], trade["fee"]
        if not all(math.isfinite(v) for v in (q, price, fee)) or price <= 0:
            raise ValueError("成交记录无效")
        fills.append((ms, symbol, q, price, fee))
    opened = tuple(sorted((s, math.fsum(q)) for s, q in initial.items() if abs(math.fsum(q)) > 1.0e-10))
    return opened, tuple(sorted(fills))


def performance(folder, state, start, through):
    principal = (
        state["capital"] if "capital" in state else state["scenario"]["notional"] * len(state["positions"])
    )
    if not math.isfinite(principal) or principal <= 0 or state["first"] > start:
        raise ValueError("账户起点或本金无效")
    periods = intervals(folder, state, start, through)
    values = []
    pairs = []
    allocation = defaultdict(list)
    series = []
    for h in periods:
        if set(h["pnl"]) != set(state["positions"]):
            raise ValueError("逐合约损益不完整")
        for symbol, v in h["pnl"].items():
            if not math.isfinite(v):
                raise ValueError("合约损益无效")
            allocation[symbol].append(v)
        value = math.fsum(h["pnl"].values())
        series.append((h["end"], value))
        if h.get("combined"):
            pairs.append(dict(index=len(values), net=value))
            values.extend((None, None))
        else:
            values.append(value)
    hours = (through - start) // HOUR
    if not allocation or len(values) != hours:
        raise ValueError("时段覆盖不足")
    _, _, dd = totals(values, pairs, 0, hours, principal)
    pnl = {s: math.fsum(v) for s, v in allocation.items()}
    net = math.fsum(pnl.values())
    best = max(pnl, key=pnl.get)
    worst = min(pnl, key=pnl.get)
    opened, orders = transactions(state, start, through)
    fees = math.fsum(t[-1] for t in orders)
    funding = math.fsum(
        v for row in state["charges"] if start <= row["time"] < through for v in row["amounts"].values()
    )
    if not math.isfinite(funding):
        raise ValueError("资金费无效")
    row = dict(
        group=folder.name,
        capital=principal,
        net=net,
        rate=net / hours,
        drawdown=dd,
        positions=len(opened),
        orders=len(orders),
        fees=fees,
        funding=funding,
        combined=len(pairs),
        last=values[-1],
        leader=best if pnl[best] > 0 else None,
        positive=max(0.0, pnl[best]),
        laggard=worst if pnl[worst] < 0 else None,
        negative=min(0.0, pnl[worst]),
    )
    return row, (principal, opened, orders, tuple(series))


def standings(root: Path, hours: int):
    if type(hours) is not int or not 1 <= hours <= 168:
        raise ValueError("统计范围为 1 至 168 个完整小时")
    accounts = {}
    ends = []
    for f in sorted(root.glob("*/paper.json")):
        state = json.loads(f.read_bytes())
        accounts[f.parent] = state
        if state["hours"]:
            end = state["hours"][-1]["end"]
            if type(end) is not int or end % HOUR:
                raise ValueError("账户截止时点无效")
            ends.append(end)
    if not ends:
        return None
    through = min(ends)
    first = through - hours * HOUR
    combined = []
    missing = []
    duplicates = defaultdict(list)
    for folder, state in accounts.items():
        if not state["hours"] or state["first"] > first:
            missing.append(dict(group=folder.name, reason="运行时间不足"))
            continue
        try:
            row, key = performance(folder, state, first, through)
        except (ValueError, KeyError, TypeError, OverflowError, FileNotFoundError):
            missing.append(dict(group=folder.name, reason="缺少完整结算或核对记录"))
            continue
        duplicates[key].append(row["group"])
        row["same"] = duplicates[key]
        combined.append(row)
    combined.sort(key=lambda item: (-item["rate"], item["group"]))
    return dict(
        first=first,
        through=through,
        latest=max(ends),
        hours=hours,
        positive=sum(r["net"] > 0 for r in combined),
        count=len(accounts),
        unique=len(duplicates),
        rows=combined,
        missing=missing,
    )
