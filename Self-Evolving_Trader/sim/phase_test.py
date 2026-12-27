from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp
from .engine import ExecutionCosts
from .net_rate import factors, targets
from .rate_fit import month_edges, sample, simulate


def phase_returns(root, frozen, begin, end, rule, stagger):
    stride = (
        rule["stride"] // 3 if stagger and rule["stride"] >= 24 and rule["stride"] % 3 == 0 else rule["stride"]
    )
    capital = frozen["capital"]
    earned = np.zeros(stride)
    drawdowns = np.zeros(stride)
    prior = np.full(stride, float(capital))
    lag = frozen["lag"]
    for left, right in month_edges(begin, end):
        view, first = sample(root, frozen["universe"], left, right)
        values = factors(view.panel)
        for offset in range(stride):
            weight, cadence = targets(values, first + offset, lag, [rule], stagger)
            x = simulate(
                view,
                weight,
                first + offset,
                cadence,
                capital + earned[offset],
                capital,
                ExecutionCosts(**frozen["costs"]),
                lag,
                frozen["turn_floor"],
            )
            curve = capital + earned[offset] + x[0].cumsum()
            peak = np.maximum.accumulate(np.r_[prior[offset], curve])[1:]
            drawdowns[offset] = max(drawdowns[offset], np.max(1 - curve / peak))
            prior[offset] = peak[-1]
            earned[offset] += x[0].sum()
    rates = earned / ((end - begin) / 3600)
    values = dict(
        median=float(np.median(rates)),
        mean=float(rates.mean()),
        worst=float(rates.min()),
        best=float(rates.max()),
        share_positive=float((rates > 0).mean()),
        max_dd_pct=float(drawdowns.max() * 100),
        entry_at_17=float(rates[17 % stride]),
        rates=rates.tolist(),
    )
    return values


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    args = cli.parse_args()
    frozen = json.loads((args.folder / "frozen.json").read_text())
    winner = frozen["leaders"][0]["rule"]
    result = {}
    for key, stagger in (("direct", False), ("stagger", True)):
        result[key] = phase_returns(args.state, frozen, timestamp(frozen["cutoff"]), args.end, winner, stagger)
        print(key, {k: round(v, 3) for k, v in result[key].items() if k != "rates"}, flush=True)
    atomic_json(args.folder / "phase.json", result)


if __name__ == "__main__":
    main()
