from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .adaptive import indicators
from .basket import timestamp, load_panel, rates, scenario_for
from .exposure import lots
from .engine import ExecutionCosts
from .harvest import shift
from .signals import changes, volatility
from .walk_forward import signals


def rolling_signals(panel, folds):
    features = indicators(panel)
    signal = np.zeros_like(panel.close)
    for row in folds:
        lo, hi = panel.time.searchsorted([timestamp(row["start"]), timestamp(row["stop"])])
        signal[lo:hi] = signals(panel, features, row["members"])[lo:hi]
    return signal


def sizes(strength, sigma, hedge, vol, bias):
    uncorrelated = strength - hedge * np.mean(strength, axis=1, keepdims=True)
    weighted = uncorrelated * np.minimum(1, vol / np.maximum(sigma, 0.0001))
    return np.clip(weighted * bias, -1.0, 1.0)


def policies():
    for hedge, vol, threshold, turn, bias in product(
        (0.0, 0.5, 1.0), (0.005, 0.01, 1.0), (0.12, 0.35, 0.55), (6, 24, 48), (1.0, 2.0)
    ):
        yield dict(hedge=hedge, vol=vol, threshold=threshold, turn=turn, bias=bias)


def simulate(p, scores, sigma, contract, rules, scenario):
    opening, exit_rate = rates(p, scenario)
    step, minimum, min_value = contract
    coll = len(rules), len(p.symbols)
    capital = scenario.notional * len(p.symbols)

    def factor(key):
        return np.asarray([r[key] for r in rules])[:, None]

    hedge, vol, bias, threshold, turn = map(factor, ("hedge", "vol", "bias", "threshold", "turn"))
    current, reserve, earned, cost, daily = [np.zeros(coll) for _ in range(5)]
    maxdd, peak, highest, hits, trades, gross, net_risk = [np.zeros(len(rules)) for _ in range(7)]
    runs = np.zeros(coll)
    days = []
    history = []
    last = p.open[0]
    for i, stamp in enumerate(p.time):
        o, c = p.open[i], p.close[i]
        payment = p.funding[i] * current
        units = current
        if (stamp // 3600) % 6 == 0:
            weight = sizes(scores[i : i + 1], sigma[i : i + 1], hedge, vol, bias)
            desired = np.sign(weight) * np.floor(abs(weight) * scenario.notional / o / step) * step
            desired = np.where((abs(desired) * o >= min_value) & (abs(desired) >= minimum), desired, 0.0)
            delta = desired - current
            changed = (
                (abs(delta) * o >= scenario.notional * threshold)
                | (desired * current < 0)
                | (abs(current) * o > 1.2 * scenario.notional)
            )
            valid = (abs(delta) >= minimum) & ((abs(delta) * o >= min_value) | (desired == 0))
            units = np.where(((stamp // 3600) % turn == 0) & valid & changed, desired, current)
        fee = abs(units - current) * o * opening[i]
        trades += (fee > 1e-9).sum(axis=1)
        close_cost = abs(units) * c * exit_rate[i]
        pnl = current * (o - last) + units * (c - o) - fee - payment - close_cost + reserve
        earned += pnl
        cost += fee
        daily += pnl
        current = units
        last = c
        reserve = close_cost
        net = earned.sum(axis=1)
        gross += abs(current * c).sum(axis=1) / capital
        net_risk += abs((current * c).sum(axis=1)) / capital
        peak = np.maximum(peak, net)
        maxdd = np.maximum(maxdd, peak - net)
        runs = np.where(pnl > 1.0e-9, runs + 1, 0)
        count = (runs >= 5).sum(axis=1)
        highest = np.maximum(highest, count)
        hits += count >= 18
        if len(rules) == 1:
            history.append(pnl[0].tolist())
        if (stamp + 3600) % 86400 == 0:
            days.append(daily.copy())
            daily.fill(0.0)
    sessions = np.asarray(days)
    total = sessions.sum(axis=2) / capital
    rates_positive = (total > 1e-10).mean(axis=0)
    positive_symbols = (earned > 1.0e-9).sum(axis=1)
    tail = np.sort(total, axis=0)[: max(1, len(days) // 20)].mean(axis=0)
    worst = np.minimum.reduce([v.sum(axis=0) for v in np.array_split(total, 3)])
    fee = (cost + reserve).sum(axis=1)
    extra = (net - 0.5 * fee) / capital
    stability = (
        total.mean(axis=0) / (total.std(axis=0) + 1.0e-6)
        + rates_positive * 2
        + positive_symbols / 20
        + worst
        + extra
        + 4 * tail
        - 2 * maxdd / capital
    )
    results = []
    for j, setup in enumerate(rules):
        results.append(
            dict(
                config=setup,
                score=float(stability[j]),
                net_pct=float(net[j] / capital * 100),
                stress_pct=float(extra[j] * 100),
                maxdd_pct=float(maxdd[j] / capital * 100),
                worst_third_pct=float(worst[j] * 100),
                worst_day_pct=float(total[:, j].min() * 100),
                average_gross_pct=float(gross[j] * 100 / len(p.time)),
                average_bias_pct=float(net_risk[j] * 100 / len(p.time)),
                profitable=int(positive_symbols[j]),
                active=int((sessions[:, j, :] != 0).any(axis=0).sum()),
                wins=int((total[:, j] > 1.0e-10).sum()),
                days=len(days),
                trades=int(trades[j]),
                peak5=int(highest[j]),
                hits=int(hits[j]),
                ex_best_pct=float((net[j] - earned[j].max()) / capital * 100),
            )
        )
    return sorted(results, key=lambda r: r["score"], reverse=True), history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--latest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folds = json.loads(args.folds.read_text())["folds"]
    latest = json.loads(args.latest.read_text())
    if latest["fit_end"] != folds[-1]["stop"]:
        raise ValueError("月份衔接错误")
    folds.append(dict(start=latest["fit_end"], stop="2026-12-25T00:00:00Z", members=latest["spec"]["members"]))
    root = args.state
    p = load_panel(root, "1h", timestamp("2025-11-15"), timestamp(folds[-1]["stop"]))
    raw = rolling_signals(p, folds)
    sigma = volatility(changes(np.log(p.close), 1), 96)
    contract = lots(p.symbols, json.loads((root / "quotes.json").read_text())["rules"])

    def run(left, right, configs, price):
        lo, hi = p.time.searchsorted([timestamp(left), timestamp(right)])
        view = p.cut(timestamp(left), timestamp(right))
        return simulate(
            view,
            shift(raw[lo:hi], 2),
            shift(sigma[lo:hi], 2),
            contract,
            configs,
            scenario_for(view, 500.0, price),
        )

    cost = ExecutionCosts(4.0, 1.0, 5.0)
    ranking, _ = run("2026-03-01", "2026-09-01", list(policies()), cost)
    eligible = [
        r
        for r in ranking
        if r["active"] == 20
        and r["stress_pct"] > 0
        and r["ex_best_pct"] > 0
        and r["profitable"] >= 10
        and r["maxdd_pct"] < 20
    ]
    winner = (eligible or ranking)[0]
    output = dict(calibration=ranking, passed=len(eligible), selected=winner)
    print("eligible", len(eligible), "selected", winner, flush=True)
    for split, left, right, setting in [
        ("test", "2026-09-01", "2026-12-01", cost),
        ("december", "2026-12-01", "2026-12-25", cost),
        ("stress", "2026-09-01", "2026-12-25", ExecutionCosts(10.0, 3.0, 5.0)),
    ]:
        values, detail = run(left, right, [winner["config"]], setting)
        output[split] = values[0]
        output[split + "_hourly"] = detail
        print(split, values[0], flush=True)
    atomic_json(args.output, output)


if __name__ == "__main__":
    main()
