from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import load_panel, metrics, rates, replay, scenario_for, timestamp, utc
from .engine import ExecutionCosts
from .signals import changes, ema, factors, persist, volatility
from .walk_forward import months


def predictors(panel):
    f = factors(panel)
    lp = np.log(panel.close)
    vol = volatility(changes(lp, 1), 96)
    volume = np.log(1 + panel.volume * panel.close)
    f["fund24"] = ema(panel.funding / panel.open, 24) * 10000
    f["fund168"] = ema(panel.funding / panel.open, 168) * 10000
    f["volatility"] = vol * 100
    f["turnover"] = ema(volume, 24)
    f["unexpected_volume"] = volume - ema(volume, 48)
    f["price_impact"] = np.divide(f["z"], np.maximum(f["volume"], 0.2))
    f["gap"] = np.divide(panel.open - np.vstack((panel.open[:1], panel.close[:-1])), panel.open * vol)
    for key in ("m3", "m12", "m24", "m72", "m168", "t48", "b96", "flow6", "fund168", "volatility"):
        if key not in f:
            continue
        market = np.median(f[key], axis=1, keepdims=True)
        f["market_" + key] = np.broadcast_to(market, panel.close.shape)
        f["residual_" + key] = f[key] - market
    return np.stack(list(f.values()), axis=-1).astype(np.float32), list(f)


def response(panel, horizon, kind):
    n = len(panel.time) - 2 - horizon
    opening = panel.open[2 : n + 2]
    close = panel.open[horizon + 2 :]
    sigma = volatility(changes(np.log(panel.close), 1), 96)[:n] * np.sqrt(horizon)
    cumulative = panel.funding.cumsum(axis=0)
    paid = cumulative[horizon + 2 :] - cumulative[2 : n + 2]
    target = (close - opening - paid) / opening
    if kind == "relative":
        target -= np.median(target, axis=1, keepdims=True)
    return np.clip(target / np.maximum(sigma, 0.003), -2.5, 2.5)


def predict(panel, x, horizon, kind, boundaries):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge

    y = response(panel, horizon, kind)
    result = {name: np.zeros_like(panel.close) for name in ("linear", "trees")}
    for left, right in zip(boundaries, boundaries[1:]):
        first, stop = panel.time.searchsorted([left, right])
        index = np.arange(336, first - horizon - 2, 3)
        if len(index) < 200:
            raise ValueError("训练集过短")
        xx = x[index].reshape(-1, x.shape[-1])
        yy = y[index].ravel()
        future = x[first:stop].reshape(-1, x.shape[-1])
        shift = xx.mean(axis=0)
        scale = xx.std(axis=0).clip(0.001)
        training = (xx - shift) / scale
        unseen = (future - shift) / scale
        for name, learner in (
            ("linear", Ridge(alpha=0.1 * len(training))),
            (
                "trees",
                HistGradientBoostingRegressor(
                    max_leaf_nodes=8,
                    max_iter=42,
                    min_samples_leaf=300,
                    learning_rate=0.075,
                    l2_regularization=40.0,
                    early_stopping=False,
                    random_state=42,
                ),
            ),
        ):
            learner.fit(training, yy)
            noise = max(0.02, float(learner.predict(training).std()))
            z = learner.predict(unseen).reshape(stop - first, -1) / noise
            result[name][first:stop] = z
    return result


def choose_time(panel, predictions, stride, threshold):
    valid = np.where(((panel.time // 3600 + 2) % stride == 0)[:, None], predictions, 0.0)
    return persist(valid, threshold)


def evaluate(panel, direction, lo, hi, costs):
    view = panel.cut(lo, hi)
    a, b = panel.time.searchsorted([lo, hi])
    scenario = scenario_for(view, 500.0, costs)
    ledger = replay(view, direction[a:b], scenario, 1, rates(view, scenario))
    result = metrics(view, ledger, scenario, lo, hi)
    daily = ledger.change.reshape(-1, 24, 20).sum(axis=(1, 2)) / 10000
    guarded = result["pnl"] - 0.5 * result["costs"]
    result["score"] = (
        daily.mean() / (daily.std() + 0.0001)
        + result["daily_positive"] / len(daily)
        + result["profitable_symbols"] / 20
        + guarded / 10000
        - result["drawdown_pct"] * 0.02
        + np.quantile(daily, 0.05) * 5
        + 0.02 * result["best_five_hours"]
    )
    result["ex_best"] = result["pnl"] - max(s["pnl"] for s in result["per_symbol"].values())
    del result["per_symbol"]
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--origin", type=timestamp, default="2025-11-15")
    cli.add_argument("--start", type=timestamp, default="2026-03-01")
    cli.add_argument("--cutoff", type=timestamp, default="2026-09-01")
    cli.add_argument("--end", type=timestamp, default="2026-12-25")
    args = cli.parse_args()
    panel = load_panel(args.state, "1h", args.origin, args.end)
    x, columns = predictors(panel)
    args.output.mkdir(parents=True, exist_ok=True)
    boundaries = months(args.start, args.end)
    costs = ExecutionCosts(4, 1, 5)
    strategies = []
    for horizon, kind in product([12, 48, 120], ["direct", "relative"]):
        pred = predict(panel, x, horizon, kind, boundaries)
        for name, values in pred.items():
            np.save(args.output / f"{name}-{kind}-{horizon}.npy", values, allow_pickle=False)
            for stride, cut in product([6, 24, 48], [0.3, 0.65, 1.0, 1.5]):
                direction = choose_time(panel, values, stride, cut)
                result = evaluate(panel, direction, args.start, args.cutoff, costs)
                params = dict(kind=kind, horizon=horizon, model=name, stride=stride, threshold=cut)
                strategies.append(dict(parameters=params, **result))
        print("completed", horizon, kind, len(strategies), flush=True)
    eligible = [s for s in strategies if s["pnl"] > 0 and s["ex_best"] > 0 and s["fills"] > 100]
    selected = max(eligible or strategies, key=lambda r: r["score"])
    setup = selected["parameters"]
    stored = args.output / "{model}-{kind}-{horizon}.npy".format(**setup)
    signal = choose_time(panel, np.load(stored), setup["stride"], setup["threshold"])
    final = dict(
        selection=selected,
        features=columns,
        reference=utc(args.cutoff),
        eligible=len(eligible),
        calibration=strategies,
        windows=[utc(t) for t in boundaries],
    )
    for key, price in (("base", costs), ("stress", ExecutionCosts(10.0, 3.0, 5.0))):
        final[key] = evaluate(panel, signal, args.cutoff, args.end, price)
        print(key, setup, final[key], flush=True)
    atomic_json(args.output / "summary.json", final)


if __name__ == "__main__":
    main()
