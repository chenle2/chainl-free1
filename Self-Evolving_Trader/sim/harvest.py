from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import Ledger, load_panel, metrics, rates, scenario_for, timestamp, utc
from .engine import ExecutionCosts
from .signals import changes, common, ema, persist, volatility


def shift(x, n):
    out = np.zeros_like(x)
    out[n:] = x[:-n]
    return out


def forecasts(panel, *, delay=2):
    p = np.log(panel.close)
    r = changes(p, 1)
    vol = volatility(r, 96)
    z = r / vol
    breadth = abs(common(z))
    typical = np.maximum(0.0001, common(ema(np.log(panel.high / panel.low), 72)))
    heat = common(np.log(panel.high / panel.low)) / typical
    both = (heat > 1.65) & (breadth > 1.0)
    gates = dict(always=np.ones_like(heat, dtype=bool))
    for level in (1.5, 2.25, 3.0, 4.0):
        surprise = (heat >= level) | (breadth > level * 1.1)
        gates[f"shock{level}"] = np.logical_or.reduce([shift(surprise, i) if i else surprise for i in range(6)])
    gates["broad"] = np.logical_or.reduce([shift(both, i) if i else both for i in range(6)])
    gates["elevated"] = ema(heat, 4) > 1.25
    gates["volatile"] = ema(heat, 4) > 1.55
    gates["flow"] = abs(common(2 * panel.buy / np.maximum(panel.volume, 0.0001) - 1)) > 0.18
    sides = dict(fixed=np.ones_like(p, dtype=np.int8))
    for n in (1, 6, 24, 72, 168):
        move = changes(p, n) / (vol * np.sqrt(n))
        sides[f"common{n}"] = np.broadcast_to(persist(common(move), 0.9 if n >= 24 else 0.3), p.shape)
        sides[f"own{n}"] = persist(move, 0.9 if n >= 24 else 0.3)
    sides["trend"] = np.broadcast_to(persist(common((p - ema(p, 24)) / (vol * np.sqrt(24))), 0.55), p.shape)
    if delay == 0:
        return sides, gates
    return ({k: shift(v, delay) for k, v in sides.items()}, {k: shift(v, delay) for k, v in gates.items()})


def hit_prices(bars, panel, goal, notional):
    slots = 3600 // bars.seconds
    shape = (len(panel.time), slots, len(panel.symbols))
    vol = bars.volume.reshape(shape)
    highs, lows = bars.high.reshape(shape), bars.low.reshape(shape)
    tick = panel.ticks[None, :]
    upper = np.ceil(panel.open * (1 + goal / 10000) / tick) * tick
    lower = np.floor(panel.open * (1 - goal / 10000) / tick) * tick
    first = 300//bars.seconds
    eligible = (vol[:, first:, :] * panel.open[:, None, :]) >= notional * 5
    take_long = np.where(eligible, highs[:, first:, :], 0.0).max(1) >= upper + tick * 0.999
    take_short = np.where(eligible, lows[:, first:, :], np.inf).min(1) <= lower - tick * 0.999
    return upper, lower, take_long, take_short


def execute(panel, signal, gate, limits, scenario, maker_bps, fee):
    upper, lower, long_hit, short_hit = limits
    exit_order = gate & np.where(signal > 0, long_hit, short_hit) & (signal != 0)
    previous = shift(np.where(exit_order, 0, signal), 1)
    entered = signal != previous
    opened = np.maximum.accumulate(np.where(entered, np.arange(len(signal))[:, None], 0), axis=0)
    units = signal * scenario.notional / np.take_along_axis(panel.open, opened, axis=0)
    remaining = np.where(exit_order, 0.0, units)
    held = shift(remaining, 1)
    execution = np.where(exit_order, np.where(signal > 0, upper, lower), panel.close)
    gross = held * (panel.open - shift(panel.close, 1)) + units * (execution - panel.open)
    turnover_open = abs(units - held) * panel.open
    turnover_close = abs(units - remaining) * execution
    reserve = abs(remaining) * panel.close * fee[1]
    costs = turnover_open * fee[0] + turnover_close * (maker_bps / 10000) + reserve - shift(reserve, 1)
    carry = held * panel.funding
    return Ledger(gross - costs - carry, entered, turnover_open + turnover_close, costs, carry, remaining)


def read(root, start, end, interval):
    full = load_panel(root, "1h", start - 400 * 3600, end)
    panel = full.cut(start, end)
    bars = load_panel(root, interval, start, end, required_funding=False)
    sides, gates = forecasts(full)
    return panel, bars, {k: v[400:] for k, v in sides.items()}, {k: v[400:] for k, v in gates.items()}


def score(net, cost, capital):
    days = net.reshape(-1, 24, net.shape[1]).sum(axis=1).sum(axis=1) / capital
    pos = net > 1e-9
    joint = (pos[:-4] & pos[1:-3] & pos[2:-2] & pos[3:-1] & pos[4:]).sum(axis=1)
    returns = np.r_[0.0, net.sum(axis=1).cumsum() / capital]
    dd = (np.maximum.accumulate(returns) - returns).max()
    wins = (days > 0).mean()
    breadth = (net.sum(axis=0) > 1.0e-9).mean()
    worst = min(row.sum() for row in np.array_split(days, 3))
    stress = returns[-1] - cost.sum() * 0.5 / capital
    hits = int(np.sum(joint >= 18))
    objective = (
        days.mean() / (days.std() + 1e-6)
        + wins
        + breadth
        + worst
        + stress
        - dd
        + 0.045 * joint.max()
        + 0.16 * np.log1p(hits)
    )
    return dict(
        score=float(objective),
        net_pct=float(100 * returns[-1]),
        stress_pct=float(100 * stress),
        drawdown_pct=float(100 * dd),
        best_five_hours=int(joint.max()),
        five_hour_hits=hits,
        positive_days=int((days > 0).sum()),
        worst_third_pct=float(worst * 100),
        profitable_symbols=int((net.sum(axis=0) > 1e-9).sum()),
    )


def train(panel, bars, sides, gates, scenario):
    candidates = []
    costs = rates(panel, scenario)
    capital = len(panel.symbols) * scenario.notional
    for goal in (12, 18, 25, 35, 50, 80):
        limits = hit_prices(bars, panel, goal, scenario.notional)
        for name, side in sides.items():
            for direction in (1, -1):
                for predicate, gate in gates.items():
                    for flat in [False, True] if predicate != "always" else [False]:
                        signal = side * direction
                        if flat:
                            signal = signal * gate
                        ledger = execute(panel, signal, gate, limits, scenario, 2.0, costs)
                        if ledger.fills.sum() < 60:
                            continue
                        row = score(ledger.change, ledger.fees, capital)
                        row.update(goal=goal, signal=name, direction=direction, gate=predicate, flat=flat)
                        candidates.append(row)
    return sorted(candidates, key=lambda v: v["score"], reverse=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--locked", type=Path)
    cli.add_argument("--interval", choices=("5m", "1m"), default="5m")
    cli.add_argument("--stress", action="store_true")
    args = cli.parse_args()
    panel, bars, sides, gates = read(args.state, args.start, args.end, args.interval)
    costs = ExecutionCosts(10.0, 3.0, 5.0) if args.stress else ExecutionCosts(4.0, 1.0, 5.0)
    scenario = scenario_for(panel, 500.0, costs)
    record = dict(
        start=utc(args.start),
        end=utc(args.end),
        interval=args.interval,
        scenario=asdict(scenario),
        symbols=panel.symbols,
    )
    if args.locked:
        model = json.loads(args.locked.read_text())
        if timestamp(model["end"]) > args.start or tuple(model["symbols"]) != panel.symbols:
            raise ValueError("样本时间重叠或品种改变")
        spec = model["winner"]
        signal = sides[spec["signal"]] * spec["direction"]
        gate = gates[spec["gate"]]
        if spec["flat"]:
            signal = signal * gate
        limits = hit_prices(bars, panel, spec["goal"], scenario.notional)
        ledger = execute(panel, signal, gate, limits, scenario, 2.0, rates(panel, scenario))
        result = metrics(panel, ledger, scenario, args.start, args.end)
        print({k: v for k, v in result.items() if k not in ("per_symbol", "scenario")})
        record.update(result, winner=spec, hourly=ledger.change.tolist())
    else:
        scores = train(panel, bars, sides, gates, scenario)
        reasonable = [r for r in scores if r["stress_pct"] > 0 and r["worst_third_pct"] > 0]
        winner = (reasonable or scores)[0]
        print(
            "candidates",
            len(scores),
            "positive",
            sum(r["net_pct"] > 0 for r in scores),
            "robust",
            len(reasonable),
            "hits",
            sum(r["five_hour_hits"] > 0 for r in scores),
            "positive_hits",
            sum(r["five_hour_hits"] > 0 and r["net_pct"] > 0 for r in scores),
        )
        print("winner", winner)
        record.update(winner=winner, candidates=scores)
    atomic_json(args.output, record)


if __name__ == "__main__":
    main()
