from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import load_panel, scenario_for, timestamp, utc
from .continuation import research
from .engine import ExecutionCosts
from .exposure import lots
from .harvest import forecasts, shift
from .minute_cache import load
from .signals import changes, volatility
from .sizing import rolling_signals, sizes


def live_weights(panel, model):
    config = model["sizing"]
    now = utc(panel.time[-1] + panel.seconds)
    fold = dict(start=model["fit_end"], stop=now, members=model["spec"]["members"])
    raw = rolling_signals(panel, [fold])
    vol = volatility(changes(np.log(panel.close), 1), 96)
    return sizes(raw[-1:], vol[-1:], config["hedge"], config["vol"], config["bias"])[0]


def context(root, folds, sizing, start, end):
    full = load_panel(root, "1h", timestamp("2025-11-15"), end)
    raw = rolling_signals(full, folds)
    sigma = volatility(changes(np.log(full.close), 1), 96)
    weights = sizes(raw, sigma, sizing["hedge"], sizing["vol"], sizing["bias"])
    other, _ = forecasts(full, delay=0)
    start_index = full.time.searchsorted(start)

    def clip(values):
        return shift(values[start_index:], 2)

    options = dict(
        base=clip(np.sign(raw)),
        short=clip(-np.ones_like(raw)),
        follow=clip(other["common6"]),
        fade=clip(-other["common6"]),
    )
    panel = full.cut(start, end)
    execution = load(root / "execution.npz", panel)
    contract = lots(panel.symbols, json.loads((root / "quotes.json").read_text())["rules"])
    return (panel, options, execution["hi"], execution["lo"], contract), (clip(weights), sizing), execution


def compare(root, folds, sizing, trials, start, end, with_delay):
    sample, allocation, execution = context(root, folds, sizing, start, end)
    output = {}
    for name, cost, data in [
        ("base", ExecutionCosts(4.0, 1.0, 5.0), "minute"),
        ("stress", ExecutionCosts(10.0, 3.0, 5.0), "late"),
    ]:
        sc = scenario_for(sample[0], 500.0, cost)
        plan = execution[data] if with_delay else None
        result, _ = research(sample, sc, trials, execution_open=plan, allocation=allocation)
        output[name] = result
    return dict(start=utc(start), end=utc(end), results=output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.state
    folds = json.loads((root / "rolling.json").read_text())["folds"]
    latest = json.loads((root / "hour-v6" / "model.json").read_text())
    if latest["fit_end"] != folds[-1]["stop"]:
        raise ValueError("缺少月度模型")
    folds.append(dict(start=latest["fit_end"], stop="2026-12-25T00:00:00Z", members=latest["spec"]["members"]))
    sizing = json.loads((root / "sizing.json").read_text())["selected"]["config"]
    policies = [json.loads((root / f"hour-v{v}" / "model.json").read_text())["continuation"] for v in (5, 6)]
    policies.append(dict(policies[0], min_move=100, style="base"))
    output = dict(config=sizing)
    for label, a, b in (
        ("calibration", "2026-03-01", "2026-09-01"),
        ("comparison", "2026-09-01", "2026-12-01"),
        ("recent", "2026-12-01", "2026-12-25"),
        ("all", "2026-03-01", "2026-12-25"),
    ):
        report = compare(root, folds, sizing, policies, timestamp(a), timestamp(b), True)
        output[label] = report
        print(label)
        for name, rows in report["results"].items():
            print(
                name,
                [
                    (
                        r["rule"]["style"],
                        round(r["net_pct"], 2),
                        round(r["drawdown_pct"], 2),
                        r["daily_positive"],
                        r["eligible_coins"],
                        r["separate_hits"],
                        r["best_five_hours"],
                    )
                    for r in rows
                ],
            )
    atomic_json(args.output, output)


if __name__ == "__main__":
    main()
