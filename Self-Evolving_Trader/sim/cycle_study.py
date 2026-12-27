from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .engine import ExecutionCosts
from .liquid_panel import load_universe
from .market_cycle import baskets, regimes, strategies
from .predicted import forecasts
from .rate_fit import sample, simulate, month_edges
from .ridge_signal import prepare


def history(roots, first, end):
    dates = []
    prices = []
    for year, root in sorted(roots.items()):
        left = max(timestamp(f"{year}-01-01"), first - 245 * 86400)
        right = min(timestamp(f"{year + 1}-01-01"), end)
        if left >= right:
            continue
        reference = load_universe(root, ["BTCUSDT"], left, right).panel
        dates.append(reference.time)
        prices.append(reference.close[:, 0])
    return np.concatenate(prices), np.concatenate(dates)


def explore(roots, cache, first, end, capital, offsets, folder):
    folder.mkdir(exist_ok=True, parents=True)
    dates = month_edges(first, end)
    btc, calendar = history(roots, first, end)
    costs = ExecutionCosts(4.0, 1.0, 5.0)
    registry = folder / "rules.json"
    template = json.loads(registry.read_text()) if registry.exists() else None
    for left, right in dates:
        stamp = utc(left)[:7]
        year = int(stamp[:4])
        view, start = sample(roots[year], "20", left, right)
        frame = view.panel
        pred = forecasts(cache[year], stamp, frame, start)
        data = prepare(frame, pred)
        direction = regimes(btc, calendar, frame.time)
        out = []
        for offset in offsets:
            j = start + offset
            sides = baskets(frame, data, j, 1)
            names = []
            values = []
            for rule, positions in strategies(sides, direction, j, 1):
                pnl, dd, fees, carry, _, turn, _, nominal = simulate(
                    view, positions, j, 6, capital, capital, costs, 1, 0.005
                )
                names.append(rule)
                values.append((pnl.sum(), dd, fees, carry, turn, nominal))
            if template is None:
                template = names
                atomic_json(registry, names)
            if names != template:
                raise ValueError("市场状态规则顺序不符")
            out.append(values)
        part = folder / f"{stamp}.tmp"
        with part.open("wb") as destination:
            np.savez_compressed(
                destination, results=np.asarray(out).transpose(1, 0, 2), offsets=offsets, start=left, end=right
            )
        part.replace(folder / f"{stamp}.npz")
        print(stamp, len(template), len(offsets), flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--market", nargs=2, action="append", required=True)
    cli.add_argument("--predictions", nargs=2, action="append", required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--capital", type=float, default=10000.0)
    cli.add_argument("--offsets", nargs="+", type=int, default=[0, 5, 11, 18, 24, 35, 47, 61])
    args = cli.parse_args()
    sources = {int(y): Path(p) for y, p in args.market}
    cache = {int(y): Path(p) for y, p in args.predictions}
    explore(sources, cache, args.start, args.end, args.capital, args.offsets, args.output)


if __name__ == "__main__":
    main()
