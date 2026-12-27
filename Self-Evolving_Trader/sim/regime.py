from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import load_panel, scenario_for, timestamp, utc
from .continuation import research
from .engine import ExecutionCosts
from .harvest import shift
from .managed import context
from .minute_cache import load
from .signals import ema
from .walk_forward import months


def features(p):
    returns = np.log(p.close / p.open)
    spread = np.log(p.high / p.low)
    median = np.median(returns, axis=1)
    movement = np.median(spread, axis=1)
    cash = np.log1p(p.volume * p.close)
    imbalance = (2 * p.buy - p.volume) / np.maximum(p.volume, 1.0e-12)
    metrics = np.column_stack(
        [
            median,
            abs(median),
            movement,
            np.mean(returns > 0, axis=1),
            np.median(abs(returns), axis=1),
            np.std(returns, axis=1),
            np.median(imbalance, axis=1),
            np.mean(abs(imbalance), axis=1),
            np.median(cash, axis=1),
            np.min(cash, axis=1),
            returns[:, 0],
            np.mean(p.funding / p.open, axis=1),
            np.mean(1.0e4 * spread >= 35, axis=1),
        ]
    )
    x = np.column_stack([metrics] + [ema(metrics, n) for n in (4, 12, 48, 168)])
    return shift(x, 2)


def opportunity(p, cache, side):
    entry = cache["minute"]
    cost = 0.0006 + np.maximum(0.0002, p.ticks / entry * 0.5)
    exit_cost = 0.0006 + np.maximum(0.0002, p.ticks / p.close * 0.5)
    maker = 0.0002
    raw = (1 + side * (cost + 0.0005)) * entry / (1 - side * maker)
    level = (np.ceil if side > 0 else np.floor)(raw / p.ticks) * p.ticks
    crossed = (cache["hi"] >= level + 0.999 * p.ticks) if side > 0 else (cache["lo"] <= level - 0.999 * p.ticks)
    px = np.where(crossed, level, p.close)
    profit = (side * (px - entry) - cost * entry - np.where(crossed, maker, exit_cost) * px) / entry
    active = np.lib.stride_tricks.sliding_window_view(profit, 5, axis=0)
    continuity = (active > 0).all(axis=2).sum(axis=1)
    total = active.sum(2).mean(axis=1)
    return continuity, total


def percentile(history, values):
    return np.searchsorted(np.sort(history), values, side="right") / len(history)


def forecast(p, cache, dates):
    from sklearn.ensemble import HistGradientBoostingRegressor

    x = features(p)
    out = {}
    for side, tag in ((1, "long"), (-1, "short")):
        breadth, profit = opportunity(p, cache, side)
        quality = breadth / 20 + np.clip(profit * 6, -0.35, 0.35)
        results = np.zeros((len(p.time), 3))
        for first, last in zip(dates, dates[1:]):
            i, j = p.time.searchsorted([first, last])
            train = slice(168, i - 6)
            estimator = HistGradientBoostingRegressor(
                max_leaf_nodes=6,
                max_iter=55,
                learning_rate=0.07,
                min_samples_leaf=90,
                early_stopping=False,
                l2_regularization=22,
                random_state=7,
            )
            estimator.fit(x[train], quality[train])
            raw = estimator.predict(x[i:j])
            reference = estimator.predict(x[train])
            results[i:j, 0] = raw
            results[i:j, 1] = percentile(reference, raw)
            results[i:j, 2] = percentile(x[train, 2], x[i:j, 2])
        out[tag] = results
    return out


def build_cases(pred, signal):
    up, down = pred["long"], pred["short"]
    chosen = np.where(up[:, 0] > down[:, 0], 1, -1)
    signal["long"] = -signal["short"]
    signal["predicted"] = np.broadcast_to(chosen[:, None], signal["base"].shape)
    candidates = []
    flags = []
    for name, values in (("score", np.maximum(up[:, 1], down[:, 1])), ("range", up[:, 2])):
        for level in (0.975, 0.99, 0.995, 0.998):
            select = values >= level
            for style in ("predicted", "base", "follow", "fade", "short", "long"):
                for cost in (2.0, 5.0, 10.0):
                    flags.append(select)
                    candidates.append(
                        dict(
                            feature=name,
                            quantile=level,
                            style=style,
                            net_bps=cost,
                            threshold=18,
                            min_move=0.0,
                            maker_bps=2.0,
                        )
                    )
    return candidates, np.column_stack(flags)


def validation(sample, weights, price, flags, candidates, costs):
    scene = scenario_for(sample[0], 500.0, costs)
    tested = []
    for at in range(0, len(candidates), 72):
        sel = slice(at, at + 72)
        results, _ = research(
            sample, scene, candidates[sel], execution_open=price, allocation=weights, triggers=flags[:, sel]
        )
        tested.extend(results)
    return tested


def key(row):
    return tuple(row["rule"][k] for k in ("feature", "quantile", "style", "net_bps"))


def run(root, folds, sizing, pred, full, lo, hi):
    panel, weights, prices = context(root, folds, sizing, lo, hi)
    sl = slice(*full.time.searchsorted([lo, hi]))
    choices, triggers = build_cases({k: v[sl] for k, v in pred.items()}, panel[1])
    base = validation(panel, weights, prices["minute"], triggers, choices, ExecutionCosts(4.0, 1.0, 5.0))
    stress = validation(panel, weights, prices["late"], triggers, choices, ExecutionCosts(10.0, 3.0, 5.0))
    other = {key(r): r for r in stress}
    return [dict(base=r, stress=other[key(r)]) for r in base]


def priority(row):
    profiles = [row["base"], row["stress"]]
    accepted = all(
        v["net_pct"] > 0
        and v["drawdown_pct"] <= 15
        and v["ex_best_pct"] > 0
        and v["daily_positive"] * 2 >= v["days"]
        for v in profiles
    )
    return (
        accepted,
        min(v["hit_months"] for v in profiles),
        min(v["separate_hits"] for v in profiles),
        min(v["score"] for v in profiles),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.state
    start, mid, end = map(timestamp, ["2026-03-01", "2026-09-01", "2026-12-25"])
    model = json.loads((root / "hour-v7" / "model.json").read_text())
    folds = json.loads((root / "rolling.json").read_text())["folds"]
    folds.append(dict(start=model["fit_end"], stop=utc(end), members=model["spec"]["members"]))
    full = load_panel(root, "1h", timestamp("2025-12-01"), end)
    cache = load(root / "execution.npz", full)
    pred = forecast(full, cache, months(start, end))
    fit = run(root, folds, model["sizing"], pred, full, start, mid)
    fit.sort(key=priority, reverse=True)
    chosen = fit[0]
    viable = sum(int(priority(r)[0]) for r in fit)
    print("rows", len(fit), "eligible", viable, "choice", key(chosen["base"]), flush=True)
    test = run(root, folds, model["sizing"], pred, full, mid, end)
    best = next(r for r in test if key(r["base"]) == key(chosen["base"]))
    atomic_json(args.output, dict(calibration=fit, passed=viable, selected=chosen, test=best))
    for tag, report in (("fit", chosen), ("test", best)):
        for scenario, v in report.items():
            print(
                tag,
                scenario,
                [
                    v[k]
                    for k in (
                        "net_pct",
                        "drawdown_pct",
                        "daily_positive",
                        "days",
                        "eligible_coins",
                        "best_five_hours",
                        "separate_hits",
                    )
                ],
                flush=True,
            )


if __name__ == "__main__":
    main()
