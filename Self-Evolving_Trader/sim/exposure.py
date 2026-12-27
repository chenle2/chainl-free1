from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import load_panel, marked_ledger, metrics, rates, scenario_for, timestamp, utc
from .engine import ExecutionCosts
from .signals import targets, changes, volatility
from .harvest import shift


@dataclass(frozen=True)
class Control:
    ceiling: float
    vol_target: float
    net_cap: float
    loss_limit: float


def lots(symbols, rules):
    return tuple(np.array([rules[s][k] for s in symbols]) for k in ("step", "minimum", "notional"))


def position_size(panel, desire, scales, notional, contract_rules, control):
    step, min_size, min_amount = lots(panel.symbols, contract_rules)
    with np.errstate(divide="ignore", invalid="ignore"):
        budgets = np.minimum(1.0, control.vol_target / np.maximum(scales, 1e-9)) * notional
    imbalance = (budgets * desire).sum(axis=1, keepdims=True)
    bias = np.maximum(0.0, abs(imbalance) - control.net_cap * notional * len(panel.symbols))
    same = imbalance * desire > 0
    total = (budgets * same).sum(axis=1, keepdims=True)
    budgets *= np.where(same, 1 - bias / np.maximum(total, 1e-9), 1.0)
    orders = np.floor(budgets / panel.open / step) * step * desire
    orders = np.where((abs(orders) >= min_size) & (abs(orders) * panel.open >= min_amount), orders, 0.0)
    prev = shift(desire, 1)
    changed = desire != prev
    units = orders.copy()
    entry = np.zeros(len(panel.symbols))
    for i in range(len(panel.time)):
        price = panel.open[i]
        last = units[i - 1] if i else np.zeros_like(entry)
        if i and panel.time[i] % 86400 == 0:
            increased = abs(last) * price > budgets[i] * control.ceiling
            reduced = np.sign(last) * np.minimum(abs(last), abs(orders[i]))
            last = np.where(increased, reduced, last)
        if i and control.loss_limit > 0:
            stopped = last * (panel.close[i - 1] - entry) <= -notional * control.loss_limit
            last = np.where(stopped, 0.0, last)
        units[i] = np.where(changed[i], orders[i], last)
        entry = np.where(changed[i], price, entry)
    return units


def trial(panel, target, vol, scenario, contract_rules, control):
    units = position_size(panel, target, vol, scenario.notional, contract_rules, control)
    ledger = marked_ledger(panel, units, abs(units - shift(units, 1)) > 1e-12, rates(panel, scenario))
    summary = metrics(panel, ledger, scenario, panel.time[0], panel.time[-1] + 3600)
    summary["max_leg"] = float(np.max(abs(units) * panel.close))
    summary["max_gross"] = float(np.max((abs(units) * panel.close).sum(axis=1)))
    summary["ex_largest"] = float(summary["pnl"] - ledger.change.sum(axis=0).max())
    summary["control"] = asdict(control)
    return summary


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    model = json.loads(args.model.read_text())
    if timestamp(model["fit_end"]) > args.start:
        cli.error("时间段与拟合期重叠")
    rules = json.loads((args.state / "quotes.json").read_text())["rules"]
    full = load_panel(args.state, "1h", timestamp("2025-11-15"), args.end)
    panel = full.cut(args.start, args.end)
    i = full.time.searchsorted(args.start)
    side = shift(targets(full, model["spec"])[i:], 2)
    vol = shift(volatility(changes(np.log(full.close), 1), 96), 2)[i:]
    spec = model["scenario"]
    scenario = scenario_for(panel, spec["notional"], ExecutionCosts(**spec["costs"]))
    points = {
        "lot": Control(1e6, 1.0, 1.0, 0.0),
        "cap": Control(1.2, 1.0, 1.0, 0.0),
        "vol": Control(1.2, 0.01, 1.0, 0.0),
        "balanced": Control(1.2, 0.01, 0.30, 0.0),
        "stop": Control(1.2, 1.0, 1.0, 0.05),
        "vol_stop": Control(1.2, 0.01, 1.0, 0.05),
        "balanced_stop": Control(1.2, 0.01, 0.30, 0.05),
    }
    results = {key: trial(panel, side, vol, scenario, rules, rule) for key, rule in points.items()}
    atomic_json(args.output, dict(start=utc(args.start), end=utc(args.end), trials=results))
    for key, v in results.items():
        print(
            key,
            *[
                round(v[k], 3)
                for k in [
                    "net_pct",
                    "drawdown_pct",
                    "daily_positive",
                    "profitable_symbols",
                    "best_five_hours",
                    "max_leg",
                    "max_gross",
                    "ex_largest",
                ]
            ],
        )


if __name__ == "__main__":
    main()
