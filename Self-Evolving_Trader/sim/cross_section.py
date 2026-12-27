from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .adaptive import normalized
from .basket import timestamp, utc
from .engine import ExecutionCosts
from .net_rate import factors, weights
from .predicted import forecasts
from .rate_fit import month_edges, sample, simulate
from .signals import changes, ema, volatility


def ranks(panel, prediction):
    f = factors(panel)
    price = np.log(panel.close)
    risk = volatility(changes(price, 1), 168)
    receipts = -panel.funding / panel.open
    carry = np.cumsum(receipts, axis=0)
    signal = {}
    for n in (24, 72, 168, 336, 672):
        momentum = changes(price, n) / (risk * np.sqrt(n))
        relative = normalized(changes(carry, n))
        signal[f"return_{n}"] = momentum
        signal[f"funded_{n}"] = momentum + 0.5 * relative
        signal[f"pressure_{n}"] = momentum * 0.5 + relative
    price_trend = np.mean([signal[f"return_{n}"] for n in (72, 168, 336, 672)], axis=0)
    net = np.mean([normalized(ema(receipts, n)) for n in (24, 72, 168, 336)], axis=0)
    short_cost = changes(carry, 24)
    high_cost = np.clip(short_cost * 500, -4, 4)
    signal.update(
        momentum=f["momentum_carry", 336],
        confirmation=price_trend + 0.5 * net,
        yield_trend=net + 0.25 * price_trend,
        insurance=price_trend + 0.5 * high_cost,
        skew=f["skew", 672],
        probability=prediction,
        value=prediction + normalized(f["skew", 672]),
        tail_aware=prediction + high_cost,
        carry=net,
        trend_aware=prediction + normalized(price_trend),
        volatility=normalized(np.log(risk)),
    )
    return signal


def grid(score):
    sellers = ("momentum", "skew", "probability", "value", "tail_aware", "trend_aware", "carry")
    buyers = [name for name in score if name not in ("volatility", "skew", "value", "tail_aware")]
    for long_count, short_count in ((2, 2), (2, 4), (4, 4)):
        longs = {k: weights(score[k], 1, "long", long_count) for k in buyers}
        shorts = {k: weights(score[k], 1, "short", short_count) for k in sellers}
        for buy, sell in product(buyers, sellers):
            spec = dict(long_score=buy, short_score=sell, long_count=long_count, short_count=short_count)
            yield spec, (longs[buy] + shorts[sell]) * 0.5


def exposure(score, rule):
    long = weights(score[rule["long_score"]], 1, "long", rule["long_count"])
    short = weights(score[rule["short_score"]], 1, "short", rule["short_count"])
    return 0.5 * (long + short)


def study(roots, forecasts_root, output, start, end, offsets, intervals):
    output.mkdir(exist_ok=True, parents=True)
    registry = output / "rules.json"
    config = json.loads((forecasts_root / "learning.json").read_text())
    c = ExecutionCosts(4.0, 1.0, 5.0)
    for a, b in month_edges(start, end):
        period = utc(a)[:7]
        view, first = sample(roots[int(period[:4])], str(config["count"]), a, b)
        data = forecasts(forecasts_root, period, view.panel, first)
        score = ranks(view.panel, data["risk_ridge_48"])
        params = []
        observations = []
        for params0, positions in grid(score):
            for step in intervals:
                params.append(dict(params0, stride=step))
                rows = []
                for offset in offsets:
                    pnl, dd, fees, fund, trades, amount, peak, used = simulate(
                        view,
                        positions,
                        first + offset,
                        step,
                        config["principal"],
                        config["principal"],
                        c,
                        config["lag"],
                        0.005,
                    )
                    rows.append((pnl.sum(), dd, fees, fund, amount, peak, used))
                observations.append(rows)
        if registry.exists() and json.loads(registry.read_text()) != params:
            raise ValueError("持仓规则定义发生变化")
        if not registry.exists():
            atomic_json(registry, params)
        metrics = np.asarray(observations)
        if not np.isfinite(metrics).all() or np.max(metrics[:, :, 5]) > 1.000001:
            raise ValueError("净值或资金占用异常")
        tmp = output / f"{period}.tmp"
        with tmp.open("wb") as f:
            np.savez_compressed(f, start=a, end=b, results=metrics, offsets=offsets)
        tmp.replace(output / f"{period}.npz")
        print(period, len(params), len(offsets), flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--market", nargs=2, action="append", required=True)
    cli.add_argument("--forecasts", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--offsets", type=int, nargs="+", default=[0, 5, 11, 18, 29, 43])
    cli.add_argument("--intervals", type=int, nargs="+", default=[12, 24, 48, 72, 120])
    args = cli.parse_args()
    sources = {int(year): Path(path) for year, path in args.market}
    study(sources, args.forecasts, args.output, args.start, args.end, args.offsets, args.intervals)


if __name__ == "__main__":
    main()
