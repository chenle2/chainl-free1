from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import load_panel, metrics, rates, scenario_for, timestamp, utc
from .engine import ExecutionCosts
from .harvest import forecasts, shift, score, execute, hit_prices
from .signals import targets

ORIGIN = "2025-11-15"


def indications(panel, spec):
    normal = targets(panel, spec)
    sides, gates = forecasts(panel, delay=0)
    sides["retain"] = normal
    sides["consensus"] = np.broadcast_to(np.sign(normal.sum(axis=1, keepdims=True)), normal.shape)
    return normal, sides, gates


def decision(features, overlay):
    normal, sides, gates = features
    gate = gates[overlay["gate"]]
    target = np.where(gate, sides[overlay["signal"]] * overlay["direction"], normal)
    return target, gate


def aligned(panel, spec, start):
    features = indications(panel, spec)
    i = panel.time.searchsorted(start)
    normal, sides, gates = features
    return (
        shift(normal, 2)[i:],
        {k: shift(x, 2)[i:] for k, x in sides.items()},
        {k: shift(x, 2)[i:] for k, x in gates.items()},
    )


def grid(inputs, panel, bars, scenario):
    prices = rates(panel, scenario)
    capital = scenario.notional * len(panel.symbols)
    trials = []
    for goal in [12, 18, 25, 40]:
        limits = hit_prices(bars, panel, goal, scenario.notional)
        for name in ("retain", "consensus", "fixed", "common6", "common24", "common72", "own6", "trend"):
            for direction in [1] if name == "retain" else [1, -1]:
                for predicate in (
                    "shock1.5",
                    "shock2.25",
                    "shock3.0",
                    "shock4.0",
                    "broad",
                    "volatile",
                    "elevated",
                ):
                    spec = dict(gate=predicate, signal=name, direction=direction, goal=goal, maker_bps=2.0)
                    side, gate = decision(inputs, spec)
                    ledger = execute(panel, side, gate, limits, scenario, spec["maker_bps"], prices)
                    summary = score(ledger.change, ledger.fees, capital)
                    median = np.median(ledger.change.sum(axis=0))
                    summary["median_pnl"] = float(median)
                    summary["overlay"] = spec
                    trials.append(summary)
    return sorted(trials, key=lambda r: r["score"], reverse=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=timestamp, required=True)
    parser.add_argument("--end", type=timestamp, required=True)
    parser.add_argument("--locked", action="store_true")
    parser.add_argument("--interval", default="5m", choices=["1m", "5m"])
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    model = json.loads(args.base.read_text())
    cutoff = timestamp(model["fit_end"])
    panel = load_panel(args.state, "1h", timestamp(ORIGIN), args.end)
    inputs = aligned(panel, model["spec"], args.start)
    panel = panel.cut(args.start, args.end)
    bars = load_panel(args.state, args.interval, args.start, args.end, required_funding=False)
    costs = ExecutionCosts(10.0, 3.0, 5.0) if args.stress else ExecutionCosts(**model["scenario"]["costs"])
    scenario = scenario_for(panel, model["scenario"]["notional"], costs)
    if args.locked:
        if args.start < cutoff:
            raise ValueError("评估区间跨入拟合时段")
        cfg = model["overlay"]
        side, gate = decision(inputs, cfg)
        limits = hit_prices(bars, panel, cfg["goal"], scenario.notional)
        ledger = execute(panel, side, gate, limits, scenario, cfg["maker_bps"], rates(panel, scenario))
        result = metrics(panel, ledger, scenario, args.start, args.end)
        print({k: v for k, v in result.items() if k not in ("per_symbol", "scenario")}, flush=True)
        result.update(hourly=ledger.change.tolist(), active_hours=int(gate.sum()), interval=args.interval)
        atomic_json(args.output, result)
        return
    if args.end != cutoff:
        raise ValueError("基础模型与附加交易规则的训练截止时间必须一致")
    args.output.mkdir(parents=True, exist_ok=True)
    trials = grid(inputs, panel, bars, scenario)
    stable = [
        r
        for r in trials
        if r["worst_third_pct"] > 0
        and r["stress_pct"] > 0
        and r["drawdown_pct"] <= 20
        and r["profitable_symbols"] >= 12
    ]
    qualified = [r for r in stable if r["five_hour_hits"]]
    winner = (qualified or stable or trials)[0]
    model.update(
        overlay=winner["overlay"],
        overlay_fit=winner,
        overlay_interval=args.interval,
        overlay_choices=len(trials),
        history_start=ORIGIN,
        fit_start=utc(args.start),
    )
    atomic_json(args.output / "model.json", model)
    atomic_json(args.output / "candidates.json", trials)
    print(len(trials), len(stable), len(qualified), winner)


if __name__ == "__main__":
    main()
