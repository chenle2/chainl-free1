from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import load_panel, positive_streaks, scenario_for, utc
from .continuation import attainable_prices, research
from .engine import ExecutionCosts
from .rolling_policy import inputs, prioritize


def quotes(root, panel):
    upper, lower, delayed = (np.zeros_like(panel.close) for _ in range(3))
    for i in range(0, len(panel.time), 24 * 10):
        stop = min(i + 240, len(panel.time))
        left = int(panel.time[i])
        right = int(panel.time[stop - 1]) + 3600
        bars = load_panel(root, "1m", left, right, required_funding=False)
        part = panel.cut(left, right)
        upper[i:stop], lower[i:stop] = attainable_prices(bars, part, 500.0)
        delayed[i:stop] = bars.open[1::60]
    return upper, lower, delayed


def audit(sample, selected, execution):
    panel = sample[0]
    output = {}
    for tag, cost, delay in (
        ("minute", ExecutionCosts(4, 1, 5), None),
        ("delayed", ExecutionCosts(4, 1, 5), execution),
        ("adverse", ExecutionCosts(10, 3, 5), execution),
    ):
        setting = scenario_for(panel, 500.0, cost)
        rows, raw = research(sample, setting, [selected], execution_open=delay)
        result = rows[0]
        earnings = np.array(raw)
        streaks, passed = positive_streaks(earnings, 5)
        events = []
        for i in np.flatnonzero(passed >= 18):
            events.append(
                dict(
                    start=utc(panel.time[i - 4]),
                    end=utc(panel.time[i] + 3600),
                    symbols=[s for s, k in zip(panel.symbols, streaks[i]) if k >= 5],
                    net=float(earnings[i - 4 : i + 1].sum()),
                )
            )
        result["events"] = events
        result["pnl_by_symbol"] = {s: float(v) for s, v in zip(panel.symbols, earnings.sum(axis=0))}
        result["daily"] = earnings.reshape(-1, 24, earnings.shape[1]).sum(axis=(1, 2)).tolist()
        result["best_hourly_pnl"] = earnings[max(0, passed.argmax() - 4) : passed.argmax() + 1].tolist()
        output[tag] = result
        print(
            tag,
            "net",
            round(result["net_pct"], 3),
            "dd",
            round(result["drawdown_pct"], 3),
            "separate",
            result["separate_hits"],
            "peak",
            result["best_five_hours"],
            "eligible",
            prioritize(result)[0],
            "profit_dates",
            result["daily_positive"],
            flush=True,
        )
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folds = json.loads(args.folds.read_text())
    result = {}
    for method in args.methods:
        config = json.loads((args.state / f"rolling-{method}.json").read_text())
        row = config["winner"]
        sample = inputs(args.state, folds, method)
        if not result:
            upper, lower, delayed = quotes(args.state, sample[0])
        panel, options, _, _, sizes = sample
        print("method", method, "start", utc(panel.time[0]), "end", utc(panel.time[-1] + 3600), flush=True)
        measured = audit((panel, options, upper, lower, sizes), row["rule"], delayed)
        result[method] = dict(calibration=row, checks=measured)
        atomic_json(args.output, result)


if __name__ == "__main__":
    main()
