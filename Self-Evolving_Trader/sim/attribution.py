from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path

from . import book_receipt
from .basket import timestamp, utc
from .live_table import write
from .paper import closing_books, executable
from .reconcile import check
from .valuation_intervals import intervals

FIELDS = [
    "起始 UTC",
    "截至 UTC（不含）",
    "共同小时数",
    "成交笔数",
    "缺少成交盘口笔数",
    "按中间价计算的行情损益 USDT",
    "调仓价差和滑点 USDT",
    "扣除调仓价差和滑点后行情损益 USDT",
    "调仓手续费 USDT",
    "资金费净支出 USDT",
    "预计平仓成本变化 USDT",
    "结算净收益 USDT",
    "每小时净收益 USDT",
]


@dataclass(frozen=True)
class Breakdown:
    count: int
    missing: int
    price_pnl: float
    spread: float
    fee: float
    funding: float
    reserve: float
    net: float

    def row(self, first, end):
        hours = (end - first) // 3600
        return [
            utc(first),
            utc(end),
            hours,
            self.count,
            self.missing,
            self.price_pnl + self.spread if not self.missing else None,
            self.spread if not self.missing else None,
            self.price_pnl,
            self.fee,
            self.funding,
            self.reserve,
            self.net,
            self.net / hours,
        ]


def midpoint(book):
    return (float(book["bids"][0][0]) + float(book["asks"][0][0])) / 2


def exit_value(quantity, books, symbol, costs):
    if abs(quantity) < 1e-10:
        return 0.0, 0.0
    if symbol not in books:
        raise ValueError(f"{symbol} 缺少结算盘口")
    book = books[symbol]
    price = executable(book, -quantity, costs)
    marked = quantity * midpoint(book)
    fee = abs(quantity) * price * costs["commission"] / 10000
    return marked, marked - quantity * price + fee


def component(folder, symbol, orders, start_qty, funding, net, opening, closing, costs):
    prior, old_reserve = exit_value(start_qty, opening, symbol, costs)
    quantity = start_qty
    flow = fee = spread = 0.0
    missing = 0
    for trade in orders:
        size = trade["quantity"]
        quantity += size
        flow += size * trade["price"]
        fee += trade["fee"]
        if not trade.get("book_sha256"):
            missing += 1
            continue
        at = trade["ts"] // 3600000 * 3600
        book = book_receipt.read(folder, at, trade)["book"]
        spread += (trade["price"] - midpoint(book)) * size
    current, new_reserve = exit_value(quantity, closing, symbol, costs)
    price_pnl = current - prior - flow
    reserve = new_reserve - old_reserve
    check(price_pnl - reserve - fee - funding, net, f"{symbol} 收益分项")
    return Breakdown(len(orders), missing, price_pnl, spread, fee, funding, reserve, net)


def account(folder, state, first, end, opening, closing):
    rows = intervals(folder, state, first, end)
    inventory = defaultdict(float)
    orders = defaultdict(list)
    for trade in state["trades"]:
        symbol = trade["symbol"]
        if symbol not in state["positions"]:
            raise ValueError("成交合约与账户不一致")
        if trade["ts"] < first * 1000:
            inventory[symbol] += trade["quantity"]
        elif trade["ts"] < end * 1000:
            orders[symbol].append(trade)
    charges = [r for r in state["charges"] if first <= r["time"] < end]
    if len({r["time"] for r in charges}) != len(charges):
        raise ValueError("资金费重复入账")
    details = {}
    for symbol in state["positions"]:
        funding = math.fsum(row["amounts"].get(symbol, 0.0) for row in charges)
        net = math.fsum(row["pnl"][symbol] for row in rows)
        details[symbol] = component(
            folder,
            symbol,
            orders[symbol],
            inventory[symbol],
            funding,
            net,
            opening,
            closing,
            state["scenario"]["costs"],
        )
    fields = {}
    for key in Breakdown.__annotations__:
        aggregate = sum if key in ("count", "missing") else math.fsum
        fields[key] = aggregate(getattr(v, key) for v in details.values())
    total = Breakdown(**fields)
    check(total.net, math.fsum(sum(h["pnl"].values()) for h in rows), "账户净收益")
    return details, total


def compare(root, names, start, stop):
    if not names or len(set(names)) != len(names):
        raise ValueError("缺少账户或存在重复账户")
    states = {}
    for name in names:
        if name in ("", ".", "..") or Path(name).name != name:
            raise ValueError("账户路径无效")
        states[name] = json.loads((root / name / "paper.json").read_text())
    first = max(s["first"] for s in states.values()) if start is None else start
    end = min(s["first"] + len(s["hours"]) * 3600 for s in states.values()) if stop is None else stop
    if first % 3600 or end % 3600 or first >= end:
        raise ValueError("各组需要完整的共同结算时段")
    opening, closing = closing_books(root, first), closing_books(root, end)
    summary, instruments = [], []
    for name, state in states.items():
        details, total = account(root / name, state, first, end, opening, closing)
        summary.append([name, *total.row(first, end)])
        instruments.extend([name, symbol, *values.row(first, end)] for symbol, values in details.items())
    return sorted(summary, key=lambda r: -r[-1]), instruments


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--groups", nargs="+")
    cli.add_argument("--start", type=timestamp)
    cli.add_argument("--end", type=timestamp)
    args = cli.parse_args()
    names = args.groups or sorted(p.parent.name for p in args.state.glob("*/paper.json"))
    summary, detail = compare(args.state, names, args.start, args.end)
    args.output.mkdir(exist_ok=True, parents=True)
    write(args.output / "costs.csv", ["账户", *FIELDS], summary)
    write(args.output / "instrument-costs.csv", ["账户", "合约", *FIELDS], detail)
    print(len(summary), len(detail), summary[0][1:4])


if __name__ == "__main__":
    main()
