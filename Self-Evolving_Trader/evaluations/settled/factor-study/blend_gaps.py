from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from blend_layers import replay_sources
import re
from sim.basket import timestamp
from sim.group_ledger import frozen, read


def uncovered(label, limit):
    if not label.startswith("year"):
        raise ValueError("仅用于年内样本")
    directory = Path("evaluations/settled/carry-share/execution")
    needed = read(directory / (label + "-requests.json"))
    match = re.fullmatch(r"year(roll|blend)([1-9][0-9]*)", label)
    assert limit == 900 and match
    stage = "year" + match.group(1) + str(int(match.group(2)) + 1)
    output = directory / (label + "-residual.json")
    if output.is_file():
        print("沿用已固定的未匹配组", len(read(output)))
        return
    market = replay_sources(stage, "-prior-to-tape.json")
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
