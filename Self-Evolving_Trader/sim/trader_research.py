from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from microstructure.watch import request
from .basket import utc
from .book_receipt import validate
from .group_ledger import read, frozen
from .paper import funding_rates
from .regime_observation import digest
from .trader_cards import stage
from .trader_plans import plan_current


def additional_market(live, root, stamp, concurrency):
    start = time.time_ns() // 1000000
    path = live / "post-depth" / f"{stamp}.json"
    if path.exists():
        return read(path)
    if not stamp * 1000 <= start < (stamp + 90) * 1000:
        raise ValueError("未到成交时间或已错过盘口")
    names = read(root / "hour-v1/model.json")["spec"]["symbols"]
    rules = read(root / "quotes.json")["rules"]
    if len(set(names)) != 20 or not 1 <= concurrency <= 3:
        raise ValueError("补充报价的数量或并发限制有误")

    def book(name):
        if time.time() >= stamp + 105:
            return name, None
        try:
            data = request("perp", "depth", dict(symbol=name, limit=100))
            at = time.time_ns() // 1000000
            ticket = dict(symbol=name, rules=rules[name], time=at, book=data, boundary=stamp)
            validate(ticket, stamp, name, at)
            if data["E"] < stamp * 1000 or at >= (stamp + 120) * 1000:
                return name, None
            return name, ticket
        except (RuntimeError, ValueError, OSError):
            return name, None

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        entries = {s: quote for s, quote in pool.map(book, names) if quote is not None}
    sample = dict(
        boundary=stamp, started_ms=start, entries=entries, unavailable=sorted(set(names) - set(entries))
    )
    frozen(path, sample)
    return sample


def payments(live, root, initial, end, output):
    first = read(initial)
    if first["end"] > end or end % 3600:
        raise ValueError("资金费更新时点异常")
    instruments = set(read(root / "hour-v1/model.json")["spec"]["symbols"])
    instruments.update(read(root / "synchronized/trial.json")["symbols"])
    if read(live / "diagnosis/index.json")["through"] != end:
        raise ValueError("当前账户尚未完成归因")
    paid = first["paid"].copy()
    for t in range(first["end"], end + 3600, 3600):
        rows = [list(row) for row in funding_rates(root, t, t + 60) if row[0] in instruments]
        if str(t) in paid and paid[str(t)] != rows:
            raise ValueError("历史资金费记录与已冻结的市场数据不同")
        paid[str(t)] = rows
    frozen(output, dict(first=first["first"], end=end, paid=paid))
    return len(paid)


def main():
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(dest="mode", required=True)
    for name in ("plan", "review", "depth", "rates"):
        sub = commands.add_parser(name)
        sub.add_argument("--live", type=Path, required=True)
        sub.add_argument("--original", type=Path, required=True)
        if name != "review":
            sub.add_argument("--time", type=int, required=True)
        if name in ("plan", "review"):
            sub.add_argument("--aligned", type=Path, required=True)
            sub.add_argument("--cards", type=Path, required=True)
        if name == "plan":
            sub.add_argument("--cases", type=int, required=True)
        if name == "review":
            sub.add_argument("--stamp", type=Path, required=True)
            sub.add_argument("--payments", type=Path, required=True)
        if name == "depth":
            sub.add_argument("--concurrency", type=int, required=True)
        if name == "rates":
            sub.add_argument("--previous", type=Path, required=True)
            sub.add_argument("--output", type=Path, required=True)
    a = cli.parse_args()
    if a.mode == "plan":
        r = plan_current(a.live, a.original, a.aligned, a.cards, a.time, a.live / "proposals", a.cases)
        plans = list(r["plans"].values())
        print(
            utc(a.time),
            a.time - r["issued_ms"] / 1000,
            len(plans),
            sum(bool(p["references"]) for p in plans),
            Counter(x["choice"] for x in plans),
            digest(a.live / "proposals" / f"{a.time}.json"),
        )
    elif a.mode == "depth":
        r = additional_market(a.live, a.original, a.time, a.concurrency)
        timing = [u["time"] / 1000 - a.time for u in r["entries"].values()]
        print(
            utc(a.time), len(timing), r["unavailable"], min(timing, default=None), max(timing, default=None)
        )
    elif a.mode == "rates":
        n = payments(a.live, a.original, a.previous, a.time, a.output)
        print(utc(a.time), n, digest(a.output))
    else:
        stage(a.live, a.original, a.aligned, a.cards, a.payments, a.stamp)


if __name__ == "__main__":
    main()
