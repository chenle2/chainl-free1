from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import positive_streaks, rates, scenario_for, timestamp
from .engine import ExecutionCosts
from .rolling_policy import inputs


def rules():
    yield dict(scope="none", goal=0, stop=0, after=0)
    for goal, stop, after in product((10, 20, 40, 80, 120, 200, 300), (0, 100, 200, 400), (0, 8, 16)):
        yield dict(scope="coin", goal=goal, stop=stop, after=after)
    for goal, stop, after in product((10, 25, 50, 100, 150, 250), (0, 100, 200), (0, 8, 16)):
        yield dict(scope="basket", goal=goal, stop=stop, after=after)


def run(sample, trial, start, end, costs):
    data, options, high, low, (step, min_qty, min_order) = sample
    left, right = data.time.searchsorted([start, end])
    panel = data.cut(start, end)
    if len(panel.time) % 24 or start % 86400 or end % 86400 or len(panel.time) != (end - start) // 3600:
        raise ValueError("需要完整连续的 UTC 交易日")
    side = options["base"][left:right]
    highs = high[left:right]
    lows = low[left:right]
    notional = 500.0
    capital = notional * len(panel.symbols)
    price_rate, exit_rate = rates(panel, scenario_for(panel, notional, costs))
    maker = 0.0002
    one = np.array([p["scope"] == "coin" for p in trial])[:, None]
    whole = np.array([p["scope"] == "basket" for p in trial])[:, None]
    enabled = one | whole
    target = np.array([p["goal"] for p in trial])[:, None] * notional / 10000
    stop = np.array([p["stop"] for p in trial])[:, None] * notional / 10000
    available = np.array([p["after"] for p in trial])[:, None]
    dims = len(trial), len(panel.symbols)
    days = []
    balance, qty, reserve, daily, commission, funding = [np.zeros(dims) for _ in range(6)]
    peak, dd, best, hits, orders = [np.zeros(len(trial)) for _ in range(5)]
    streak = np.zeros(dims, dtype=int)
    blocked = np.zeros(dims, dtype=bool)
    prev = panel.open[0]
    for i in range(len(panel.time)):
        slot = i % 24
        if slot == 0:
            blocked.fill(False)
            daily.fill(0.0)
        else:
            basket = daily.mean(axis=1, keepdims=True)
            metric = np.where(whole, basket, daily)
            blocked |= enabled & (((metric >= target) & (available <= slot)) | ((stop > 0) & (metric <= -stop)))
        o, c = panel.open[i], panel.close[i]
        signed = side[i] * ~blocked
        entry = signed * np.floor(notional / o / step) * step
        entry = np.where((abs(entry) >= min_qty) & (abs(entry) * o >= min_order), entry, 0.0)
        unchanged = qty * signed > 0
        if slot == 0:
            unchanged &= abs(qty) * o < 1.2 * notional
        next_qty = np.where(unchanged, qty, entry)
        fees = abs(next_qty - qty) * o * price_rate[i]
        orders += (abs(next_qty - qty) > 1e-10).sum(1)
        paid = qty * panel.funding[i]
        open_pnl = qty * (o - prev) + reserve - fees - paid
        nz = np.where(next_qty == 0, 1.0, next_qty)
        level = (target - daily - open_pnl + nz * o) / (nz - abs(nz) * maker)
        tick = panel.ticks
        upper = np.maximum(np.ceil(level / tick) * tick, o + tick)
        lower = np.minimum(np.floor(level / tick) * tick, o - tick)
        hit = (
            one
            & (available <= slot)
            & (
                ((next_qty > 0) & (highs[i] >= upper + tick * 0.999))
                | ((next_qty < 0) & (lows[i] <= lower - tick * 0.999))
            )
        )
        price = np.where(hit, np.where(next_qty > 0, upper, lower), c)
        qty = np.where(hit, 0.0, next_qty)
        maker_fee = hit * abs(next_qty) * price * maker
        reserve = abs(qty) * c * exit_rate[i]
        pnl = open_pnl + next_qty * (price - o) - maker_fee - reserve
        orders += hit.sum(1)
        commission += fees + maker_fee
        funding += paid
        balance += pnl
        daily += pnl
        blocked |= hit
        prev = c
        total = balance.sum(1)
        peak = np.maximum(peak, total)
        dd = np.maximum(dd, peak - total)
        streak = np.where(pnl > 1.0e-9, streak + 1, 0)
        joint = (streak >= 5).sum(1)
        best = np.maximum(best, joint)
        hits += joint >= 18
        if slot == 23:
            days.append(daily.copy())
    result = []
    per_day = np.array(days)
    for j, cfg in enumerate(trial):
        results = per_day[:, j]
        combined = results.sum(1)
        joint_runs, _ = positive_streaks(results, 1)
        portfolio_runs, _ = positive_streaks(combined[:, None], 1)
        levels = (joint_runs >= 1).sum(1)
        net = float(combined.sum())
        draw = float(dd[j] / capital)
        gross_cost = float((commission[j] + reserve[j]).sum())
        freq = float((combined > 1.0e-9).mean())
        tail = np.mean(np.sort(combined)[: max(1, len(combined) // 20)])
        worst = min(sub.sum() / capital for sub in np.array_split(combined, 3))
        robust = (net - 0.5 * gross_cost) / capital
        score = 3 * freq + robust - 2 * draw + tail / capital * 3 + worst + 0.02 * np.sum(balance[j] > 1e-9)
        result.append(
            dict(
                rule=cfg,
                score=float(score),
                net_pct=net / capital * 100,
                drawdown_pct=draw * 100,
                stress_proxy_pct=robust * 100,
                fees=gross_cost,
                funding=float(funding[j].sum()),
                trades=int(orders[j]),
                days=len(days),
                winning_days=int((combined > 1.0e-9).sum()),
                longest_days=int(portfolio_runs.max()),
                same_eighteen_days=int(np.sort(joint_runs, axis=1)[:, -18].max()),
                min_day_pct=float(combined.min() / capital * 100),
                worst_third_pct=float(worst * 100),
                d18=int((levels >= 18).sum()),
                profitable_symbols=int((balance[j] > 0).sum()),
                best_five_hours=int(best[j]),
                hits=int(hits[j]),
                daily=combined.tolist(),
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("vote", "top", "slow", "neutral"), required=True)
    args = parser.parse_args()
    walk = json.loads(args.folds.read_text())
    sample = inputs(args.state, walk, args.method)
    start = timestamp("2026-03-01")
    cutoff = timestamp("2026-09-01")
    end = timestamp("2026-12-01")
    cfg = list(rules())
    scores = run(sample, cfg, start, cutoff, ExecutionCosts(4.0, 1.0, 5.0))
    eligible = [
        s
        for s in scores
        if s["stress_proxy_pct"] > 0 and s["drawdown_pct"] < 25 and s["profitable_symbols"] >= 10
    ]
    best = max(eligible or scores, key=lambda x: x["score"])
    treatments = [cfg[0], best["rule"]]
    plain = run(sample, treatments, cutoff, end, ExecutionCosts(4.0, 1.0, 5.0))
    stress = run(sample, treatments, cutoff, end, ExecutionCosts(10.0, 3.0, 5.0))
    for s in scores:
        del s["daily"]
    result = dict(
        method=args.method,
        fit=scores,
        number_eligible=len(eligible),
        chosen=best["rule"],
        test=plain,
        stress=stress,
    )
    atomic_json(args.output, result)
    print(args.method, len(eligible), best["rule"], flush=True)
    for item in plain + stress:
        print(
            {
                k: v
                for k, v in item.items()
                if k
                in (
                    "net_pct",
                    "drawdown_pct",
                    "winning_days",
                    "longest_days",
                    "d18",
                    "same_eighteen_days",
                    "best_five_hours",
                )
            }
        )


if __name__ == "__main__":
    main()
