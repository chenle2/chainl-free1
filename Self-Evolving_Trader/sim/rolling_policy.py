from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .adaptive import indicators
from .basket import load_panel, scenario_for, timestamp
from .continuation import attainable_prices, research, rules, momentum_rules
from .engine import ExecutionCosts
from .exposure import lots
from .harvest import forecasts, shift
from .signals import persist
from .walk_forward import signals


def inputs(root, folds, method):
    start = timestamp(folds["folds"][0]["start"])
    end = timestamp(folds["folds"][-1]["stop"])
    full = load_panel(root, "1h", timestamp(folds["origin"]), end)
    base = np.zeros_like(full.close, dtype=np.int8)
    groups = indicators(full)
    for row in folds["folds"]:
        members = row["members"] if method != "top" else [row["top"]]
        raw = signals(full, groups, members)
        if method == "neutral":
            raw = raw - raw.mean(axis=1, keepdims=True)
        left, right = full.time.searchsorted([timestamp(row["start"]), timestamp(row["stop"])])
        base[left:right] = persist(raw, 0.3 if method in ("neutral", "slow") else 0.0)[left:right]
    del groups
    other, _ = forecasts(full, delay=0)
    choices = dict(
        base=base,
        consensus=np.broadcast_to(np.sign(base.sum(axis=1, keepdims=True)), base.shape),
        follow=other["common6"],
        fade=-other["common6"],
        short=-np.ones_like(base),
        long=np.ones_like(base),
    )
    i = full.time.searchsorted(start)
    options = {name: shift(x, 2)[i:] for name, x in choices.items()}
    panel = full.cut(start, end)
    bars = load_panel(root, "5m", start, end, required_funding=False)
    upper, lower = attainable_prices(bars, panel, 500.0)
    ruleset = json.loads((root / "quotes.json").read_text())["rules"]
    return panel, options, upper, lower, lots(panel.symbols, ruleset)


def evaluate_rules(panel, scoring):
    cases = list(momentum_rules()) + list(rules())
    tested = []
    for at in range(0, len(cases), 136):
        batch, _ = research(panel, scoring, cases[at : at + 136])
        tested.extend(batch)
    return tested


def prioritize(row):
    feasible = (
        row["net_pct"] > 0
        and row["stressed_pct"] > 0
        and row["ex_best_pct"] > 0
        and row["drawdown_pct"] < 25.0
        and row["daily_positive"] * 2 >= row["days"]
        and row["eligible_coins"] >= 10
    )
    return (int(feasible), row["hit_months"], row["separate_hits"], row["positive_months"], row["score"])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--folds", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--method", choices=["vote", "top", "neutral", "slow"], required=True)
    args = cli.parse_args()
    folds = json.loads(args.folds.read_text())
    sample = inputs(args.state, folds, args.method)
    scenarios = scenario_for(sample[0], 500.0, ExecutionCosts(4.0, 1.0, 5.0))
    rows = sorted(evaluate_rules(sample, scenarios), key=prioritize, reverse=True)
    best = rows[0]
    result = dict(
        method=args.method,
        first=folds["folds"][0]["start"],
        end=folds["folds"][-1]["stop"],
        passed=sum(prioritize(r)[0] for r in rows),
        trials=len(rows),
        winner=best,
        candidates=rows,
    )
    atomic_json(args.output, result)
    print(
        "trials",
        len(rows),
        "eligible",
        result["passed"],
        "winning days",
        best["daily_positive"],
        "net",
        best["net_pct"],
        "separate hits",
        best["separate_hits"],
        "hit months",
        best["hit_months"],
        "rule",
        best["rule"],
        flush=True,
    )


if __name__ == "__main__":
    main()
