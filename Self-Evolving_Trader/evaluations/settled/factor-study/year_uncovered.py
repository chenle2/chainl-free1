from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from pressure_price import prices
from sim.basket import timestamp
from sim.group_ledger import frozen, read


def uncovered(label, limit):
    if not label.startswith("year"):
        raise ValueError("仅用于年内样本")
    directory = Path("evaluations/settled/carry-share/execution")
    needed = read(directory / (label + "-requests.json"))
    market = prices(timestamp("2026-01-01"), limit)
    missing = defaultdict(list)
    remaining = 0
    for file, entries in needed.items():
        for order in entries:
            _, when, name, qty, _ = order
            stamp = timestamp(when)
            count = sum(market.get(stamp, name, qty, delay) is None for delay in (0, 60, 180))
            if count:
                missing[file].append(order)
                remaining += count
    output = directory / (label + "-residual.json")
    frozen(output, dict(missing))
    print("uncovered", len(missing), sum(map(len, missing.values())), remaining, flush=True)
    print(list(missing)[:8])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("limit", type=int)
    args = parser.parse_args()
    uncovered(args.name, args.limit)
