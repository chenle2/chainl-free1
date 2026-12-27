from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import load_panel, metrics, positive_streaks, rates, replay, scenario_for, timestamp, utc
from .engine import ExecutionCosts
from .signals import candidates, targets


def robustness(net, costs, capital):
    by_day = net.reshape(-1, 24, net.shape[1]).sum(axis=1)
    daily = by_day.sum(axis=1) / capital
    mean = daily.mean()
    sigma = daily.std() + 0.0005
    rolling = [row.sum() for row in np.array_split(daily, 3)]
    breadth = (net.sum(axis=0) > 1e-9).mean()
    _, counts = positive_streaks(net, 5)
    success = counts[4:]
    largest = np.sort(success)[-10:]
    total = net.sum()
    pnl = np.r_[0.0, daily.cumsum()]
    dd = (np.maximum.accumulate(pnl) - pnl).max()
    frequency = (daily > 1e-9).mean()
    stressed = (total - costs * 0.5) / capital
    score = (
        mean / sigma * 3
        + 0.55 * breadth
        + frequency
        + 0.8 * min(rolling)
        - dd
        + 0.25 * stressed
        + 0.035 * largest.mean()
        + 0.018 * success.mean()
        + 0.25 * (success >= 18).mean()
    )
    return dict(
        score=float(score),
        win_days=int((daily > 1e-9).sum()),
        days=len(daily),
        pnl=float(total),
        drawdown=float(dd),
        positive_coins=int((net.sum(axis=0) > 1e-9).sum()),
        stress_return=float(stressed),
        five_hour_max=int(success.max()),
        five_hour_hits=int((success >= 18).sum()),
        folds=rolling,
    )


def optimize(panel, scenario, train_end):
    sl = slice(int(panel.time.searchsorted(train_end)), None)
    validation = panel.cut(train_end, int(panel.time[-1]) + panel.seconds)
    fee = rates(validation, scenario)
    scores = []
    for spec, target in candidates(panel, train_end):
        ledger = replay(validation, target[sl], scenario, 1, fee)
        if np.min(ledger.fills.sum(axis=0)) == 0:
            continue
        result = robustness(ledger.change, ledger.fees.sum(), len(panel.symbols) * scenario.notional)
        scores.append(dict(spec=spec, **result))
    if not scores:
        raise ValueError("无有效候选")
    return sorted(scores, key=lambda row: row["score"], reverse=True)


def evaluate(panel, spec, scenario, start):
    side = targets(panel, spec)
    test = panel.cut(start, int(panel.time[-1]) + panel.seconds)
    ledger = replay(test, side[-len(test.time) :], scenario, 1, rates(test, scenario))
    result = metrics(test, ledger, scenario, int(test.time[0]), int(test.time[-1]) + test.seconds)
    result["hourly"] = ledger.change.tolist()
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, default="2025-11-15")
    cli.add_argument("--train-end", type=timestamp, default="2026-06-01")
    cli.add_argument("--test-start", type=timestamp, default="2026-09-01")
    cli.add_argument("--test-end", type=timestamp, default="2026-12-25")
    cli.add_argument("--commission", type=float, default=5.0)
    cli.add_argument("--slippage", type=float, default=1.0)
    cli.add_argument("--spread", type=float, default=4.0)
    cli.add_argument("--notional", type=float, default=500.0)
    cli.add_argument("--locked", type=Path)
    args = cli.parse_args()
    if not args.start < args.train_end < args.test_start < args.test_end:
        cli.error("训练、验证、测试时间顺序无效")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.locked:
        spec = json.loads(args.locked.read_text())["spec"]
        panel = load_panel(args.state, "1h", args.start, args.test_end)
        for key, spread, slippage in (("test", args.spread, args.slippage), ("stress", 10.0, 3.0)):
            scenario = scenario_for(panel, args.notional, ExecutionCosts(spread, slippage, args.commission))
            result = evaluate(panel, spec, scenario, args.test_start)
            atomic_json(args.output / (key + ".json"), result)
            print(key, {k: v for k, v in result.items() if k not in ("per_symbol", "scenario", "hourly")})
        return
    panel = load_panel(args.state, "1h", args.start, args.test_start)
    scenario = scenario_for(panel, args.notional, ExecutionCosts(args.spread, args.slippage, args.commission))
    scores = optimize(panel, scenario, args.train_end)
    winner = scores[0]
    result = evaluate(panel, winner["spec"], scenario, args.train_end)
    stage = dict(
        train_start=utc(args.start),
        train_end=utc(args.train_end),
        validation_end=utc(args.test_start),
        choices=len(scores),
        scenario=asdict(scenario),
        spec=winner["spec"],
        validation=winner,
    )
    atomic_json(args.output / "candidates.json", scores)
    atomic_json(args.output / "validation.json", result)
    atomic_json(args.output / "model.json", stage)
    print("selected", stage)


if __name__ == "__main__":
    main()
