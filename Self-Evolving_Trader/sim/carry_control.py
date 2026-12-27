from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .directional import hold
from .engine import ExecutionCosts
from .ridge_signal import prepare
from .predicted import forecasts
from .rate_fit import month_edges, sample, simulate
from .rotation_fit import save_month


def grid(data, phase, lag):
    neutral = hold(data.neutral, phase, lag, 48)
    for name, raw in data.baskets.items():
        period = 6 if name == "skew" else 72
        short = hold(raw, phase, lag, period)
        for key, active in data.market.items():
            for span in (24, 72):
                switch = hold(active, phase, lag, span)
                left = (1 - switch) * neutral
                right = switch * short
                for filt, disabled in data.filters.items():
                    for stride in (6, 24, 72):
                        if stride > period or (key != "all" and (stride > span or stride > 48)):
                            continue
                        if key in ("all", "mix") and span != 72:
                            continue
                        spec = dict(base=name, regime=key, switch=span, filter=filt, stride=stride)
                        yield spec, left + np.where(hold(disabled, phase, lag, stride), 0.0, right)


def scan(roots, cache, folder, start, end):
    folder.mkdir(exist_ok=True, parents=True)
    table = folder / "rotation.json"
    cfg = json.loads((cache / "learning.json").read_text())
    for left, right in month_edges(start, end):
        stamp = utc(left)[:7]
        view, first = sample(roots[int(stamp[:4])], str(cfg["count"]), left, right)
        inputs = prepare(view.panel, forecasts(cache, stamp, view.panel, first))
        params = dict(
            start=left,
            end=right,
            size=cfg["count"],
            capital=cfg["principal"],
            lag=cfg["lag"],
            minimum=0.005,
            forecasts=str(cache),
        )
        names = []
        values = []
        for rule, target in grid(inputs, first, params["lag"]):
            pnl, dd, fees, funding, orders, turnover, peak, gross = simulate(
                view,
                target,
                first,
                rule["stride"],
                params["capital"],
                params["capital"],
                ExecutionCosts(4, 1, 5),
                params["lag"],
                params["minimum"],
            )
            names.append(rule)
            values.append((pnl.sum(), dd, fees, funding, orders, turnover, peak, gross / len(pnl)))
        if table.exists() and json.loads(table.read_text()) != names:
            raise ValueError("策略候选不一致")
        if not table.exists():
            atomic_json(table, names)
        save_month(folder / f"{stamp}.npz", params, names, np.asarray(values))
        print(stamp, len(names), flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--market", nargs=2, action="append", required=True)
    cli.add_argument("--forecasts", type=Path, required=True)
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    args = cli.parse_args()
    scan({int(y): Path(f) for y, f in args.market}, args.forecasts, args.folder, args.start, args.end)


if __name__ == "__main__":
    main()
