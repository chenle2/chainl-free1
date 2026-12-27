from __future__ import annotations

from dataclasses import dataclass
import itertools

import numpy as np

from .adaptive import normalized
from .net_rate import factors, weights
from .signals import changes, ema, volatility


@dataclass(frozen=True)
class Signals:
    scores: dict
    exposure: dict


def collect(frame):
    f = factors(frame)
    close = np.log(frame.close)
    ret = changes(close, 1)
    vol = volatility(ret, 144)
    medium = f["momentum_carry", 336]
    momentum = np.mean([normalized(f["momentum", t]) for t in (72, 168, 336)], axis=0)
    alpha = np.mean([f["residual", t] for t in (72, 168, 336)], axis=0)
    cost = np.mean([f["carry", t] for t in (24, 72, 168, 336)], axis=0)
    size = normalized(np.log1p(ema(frame.close * frame.volume, 168)))
    vol_score = normalized(np.log(vol))
    skew = f["skew", 672]
    trend = (close - ema(close, 336)) / vol
    smooth = normalized(trend) + cost * 0.5 - vol_score * 0.25
    ranks = dict(
        momentum_carry=medium,
        skew=skew,
        trend=smooth,
        residual=alpha,
        carry=cost,
        breakout=momentum + cost * 0.35,
        reversal=-alpha,
        quality=size - vol_score + cost * 0.5,
        trend_skew=momentum + normalized(skew) + cost * 0.3,
        defensive=cost * 0.5 + normalized(skew) - vol_score,
        short_term=f["return", 72] / vol,
        efficiency=f["efficiency", 672],
    )
    avg = np.median(ret, axis=1, keepdims=True)
    market = np.cumsum(avg, axis=0)
    risk = volatility(avg, 168)
    funding = frame.funding / frame.open
    hourly = np.mean(np.clip(funding, -0.001, 0.001), axis=1, keepdims=True)
    exposure = {}
    for span in (72, 168, 336, 672):
        value = changes(market, span) / np.maximum(risk * np.sqrt(span), 1e-6)
        breadth = np.mean(np.sign(changes(close, span)), axis=1, keepdims=True)
        exposure[f"trend_{span}"] = np.clip(value, -1, 1)
        exposure[f"breadth_{span}"] = np.clip(1.5 * breadth, -1, 1)
    exposure["consensus"] = np.mean(list(exposure.values()), axis=0)
    if "BTCUSDT" in frame.symbols:
        exposure["btc"] = bitcoin(frame, close, vol)
    exposure["carry"] = np.tanh(-ema(hourly, 72) * 50000)
    exposure["carry_trend"] = (exposure["consensus"] + exposure["carry"]) / 2
    exposure["fade"] = -exposure["consensus"]
    exposure["neutral"] = np.zeros_like(avg)
    exposure["short"] = np.full_like(avg, -1.0)
    exposure["long"] = np.ones_like(avg)
    return Signals(ranks, exposure)


def bitcoin(frame, close, vol):
    k = frame.symbols.index("BTCUSDT")
    return np.mean(
        [np.tanh(changes(close, n)[:, k : k + 1] / (vol[:, k : k + 1] * np.sqrt(n))) for n in (168, 336, 672)],
        axis=0,
    )


def candidates():
    same = [
        (name, name)
        for name in (
            "momentum_carry",
            "trend",
            "carry",
            "breakout",
            "trend_skew",
            "short_term",
            "efficiency",
            "quality",
            "skew",
            "residual",
            "reversal",
        )
    ]
    mixed = list(
        itertools.product(
            ("momentum_carry", "trend", "quality", "breakout", "efficiency", "carry"),
            ("skew", "momentum_carry", "defensive", "trend_skew"),
        )
    )
    return list(dict.fromkeys(same + mixed))


def basket_weights(signals, count):
    out = {}
    for label, scores in signals.scores.items():
        if not np.isfinite(scores).all():
            raise ValueError(f"{label} 存在无效信号")
        for side in ("short", "long"):
            out[label, side] = weights(scores, 1, side, count)
    return out


def mix(orders, regime, buying, selling):
    return (1.0 + regime) * 0.5 * orders[buying, "long"] + (1.0 - regime) * 0.5 * orders[selling, "short"]


def split(components, rule):
    base = components.exposure[rule["regime"]]
    bias = rule["bias"]
    if bias == "balanced":
        return base
    if bias == "bear":
        return np.minimum(0.0, base)
    if bias == "bull":
        return np.maximum(0.0, base)
    if bias == "short":
        return (base - 1.0) * 0.5
    if bias == "sign":
        return np.sign(base)
    raise ValueError("未知的多空分配规则")


def exposure_grid(components):
    for name in components.exposure:
        for bias in ("balanced", "bear", "bull", "short", "sign"):
            if name in ("short", "long", "neutral") and bias != "balanced":
                continue
            choice = dict(regime=name, bias=bias)
            yield choice, split(components, choice)


def decisions(components, rule):
    orders = basket_weights(components, rule["k"])
    value = mix(orders, split(components, rule), rule["buying"], rule["selling"])
    if np.max(np.sum(abs(value), axis=1)) > 1.0000001 or np.max(abs(value)) > 0.2500001:
        raise ValueError("策略权重超出预算")
    return value
