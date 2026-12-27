from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from math import gcd
import itertools

import numpy as np

from .net_rate import factors, weights
from .signals import changes, ema, volatility


@dataclass(frozen=True)
class Inputs:
    core: np.ndarray
    short: np.ndarray
    long: np.ndarray
    indicators: dict


def evidence(frame):
    f = factors(frame)
    lp = np.log(frame.close)
    ret = changes(lp, 1)
    market = np.cumsum(np.mean(np.clip(ret, -0.05, 0.05), axis=1, keepdims=True), axis=0)
    btc = lp[:, [frame.symbols.index("BTCUSDT")]]
    cost = np.mean(np.clip(frame.funding / frame.open, -0.0005, 0.0005), axis=1, keepdims=True)
    trend = {}
    for n in (72, 168, 336, 672):
        for name, price in [("market", market), ("btc", btc)]:
            risk = np.maximum(volatility(changes(price, 1), 168), 1e-6) * np.sqrt(n)
            trend[name, n] = changes(price, n) / risk
            trend[name + "_ema", n] = (price - ema(price, n)) / risk * 2
        trend["breadth", n] = 2.0 * np.sign(changes(lp, n)).mean(axis=1, keepdims=True)
        trend["agreement", n] = (trend["market", n] + trend["btc", n] + trend["breadth", n]) / 3
        trend["carry", n] = ema(cost, n) * 1e5
        trend["carry_trend", n] = 0.5 * (trend["agreement", n] + trend["carry", n])
    trend["combined", 0] = np.mean([trend["agreement", n] for n in (72, 168, 336, 672)], axis=0)
    return Inputs(
        weights(f["momentum_carry", 336], 1, "both", 2),
        weights(f["skew", 672], 1, "short", 4),
        weights(f["relative_trend", 168], 1, "long", 4),
        trend,
    )


def hold(series, first, lag, interval):
    rows = np.arange(len(series))
    source = rows - ((rows - first + 1 + lag) % interval)
    return series[source.clip(0)]


def components(data, first, lag):
    return hold(data.core, first, lag, 48), hold(data.long, first, lag, 12), hold(data.short, first, lag, 6)


def combine(sleeves, switch, side, intensity):
    neutral, long, short = sleeves
    bull = np.maximum(switch, 0.0) * intensity if side in ("both", "bull") else 0.0
    bear = np.maximum(-switch, 0.0) * intensity if side in ("both", "bear") else 0.0
    return (1.0 - bull - bear) * neutral + bull * long + bear * short


def state(signal, threshold):
    if threshold < 0:
        return np.clip(signal, -1.0, 1.0)
    return (abs(signal) > threshold).astype(float) * np.sign(signal)


def rotation(data, rule, first, lag):
    series = data.indicators[rule["indicator"], rule["horizon"]]
    values = state(series, rule["threshold"])
    switch = hold(values, first, lag, rule["cadence"])
    return combine(components(data, first, lag), switch, rule["side"], rule["intensity"])


def grid(data, first, lag):
    sleeves = components(data, first, lag)
    for (key, horizon), signal in data.indicators.items():
        for threshold in (-1.0, 0.0, 0.5, 1.0):
            values = state(signal, threshold)
            for interval in (6, 24, 48, 168):
                switch = hold(values, first, lag, interval)
                for side, intensity in itertools.product(("both", "bear", "bull"), (0.5, 1.0)):
                    rule = dict(
                        indicator=key,
                        horizon=horizon,
                        threshold=threshold,
                        side=side,
                        intensity=intensity,
                        cadence=interval,
                    )
                    yield rule, combine(sleeves, switch, side, intensity)


def allocate(data, rules, first, lag):
    weights = np.zeros_like(data.core)
    if not rules:
        return weights, 6
    for rule in rules:
        weights += rotation(data, rule, first, lag) / len(rules)
    if (
        not np.isfinite(weights).all()
        or np.max(abs(weights).sum(1)) > 1.00000001
        or np.max(abs(weights)) > 0.25000001
    ):
        raise ValueError("切换持仓超出额度")
    return weights, reduce(gcd, [6] + [r["cadence"] for r in rules])
