from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re
from sim.execution_prices import SampledPrices
from sim.basket import timestamp
from sim.group_ledger import read, frozen

DST = Path("evaluations/settled/carry-share/execution")


def sample_folder(year, prefix, limit):
    prices = SampledPrices()
    for kind in ("depth-check", "tape-check"):
        for folder in sorted(Path("evaluations").rglob(kind)):
            for file in sorted(folder.glob("*_" + str(year) + "-*.json")):
                if not file.stem[-10:].startswith(prefix):
                    continue
                raw = read(file)
                for data in raw["orders"]:
                    data["slots"] = {k: v for k, v in data["slots"].items() if v.get("seconds", 30) <= limit}
                    if "partial_curves" in data:
                        data["partial_curves"] = {
                            k: v for k, v in data["partial_curves"].items() if v["seconds"] <= limit
                        }
                prices.add(raw)
    return prices


def report(key, seconds):
    if not re.fullmatch(r"week202[456](-[a-z0-9]+)?", key):
        raise ValueError("批次未知")
    year = key[4:8]
    items = read(DST / (key + "-requests.json"))
    targets = defaultdict(list)
    complete = 0
    residual = 0
    market = sample_folder(year, year, seconds)
    for day, group in items.items():
        for entry in group:
            _, when, symbol, volume, _ = entry
            assert when[:4] == year and symbol + "_" + when[:10] == day
            tick = timestamp(when)
            misses = sum(market.get(tick, symbol, volume, d) is None for d in (0, 60, 180))
            if misses:
                targets[day].append(entry)
                residual += misses
            else:
                complete += 1
    frozen(DST / (key + "-residual.json"), dict(targets))
    print(key, len(items), complete, len(targets), sum(len(v) for v in targets.values()), residual)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("limit", type=int)
    p = cli.parse_args()
    report(p.tag, p.limit)
