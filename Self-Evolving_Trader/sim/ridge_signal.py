from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .adaptive import normalized
from .directional import hold
from .net_rate import factors, weights
from .signals import changes, ema, volatility


def columns(p):
    lp = np.log(p.close)
    ret = changes(lp, 1)
    size = np.log1p(p.volume * p.close)
    flow = 2 * p.buy / np.maximum(p.volume, 1.0e-8) - 1
    sigma = volatility(ret, 168)
    fund = p.funding / p.open
    index = np.median(ret, axis=1, keepdims=True)
    beta = ema(ret * index, 336) / np.maximum(ema(index**2, 336), 1.0e-9)
    residual = np.cumsum(ret - index * np.clip(beta, 0, 2.5), axis=0)
    liquidity = ema(size, 72)
    features = dict(
        log_volatility=np.log(sigma),
        size=liquidity,
        beta=beta,
        relative_volatility=normalized(np.log(sigma)),
        relative_size=normalized(liquidity),
        price_range=ema(np.log(p.high / p.low), 24),
        trading_cost=p.ticks / p.close,
        volume_shock=ema(size, 12) - liquidity,
        last_return=ret / sigma,
    )
    for n in (6, 24, 72, 168, 336, 672):
        scaled = sigma * np.sqrt(n)
        change = changes(lp, n)
        dist = (lp - ema(lp, n)) / scaled
        funding = ema(-fund, n)
        upper = pd.DataFrame(lp).rolling(n, min_periods=1).max().to_numpy()
        lower = pd.DataFrame(lp).rolling(n, min_periods=1).min().to_numpy()
        for key, value in (
            ("trend", change / scaled),
            ("proximity", dist),
            ("residual", normalized(changes(residual, n))),
            ("relative", normalized(change)),
            ("carry", np.arcsinh(funding * 10000)),
            ("ranked_carry", normalized(funding)),
            ("drawdown", (lp - upper) / scaled),
            ("bounce", (lp - lower) / scaled),
            ("skew", ema(np.clip(ret / volatility(ret, n), -5, 5) ** 3, n)),
            ("order_flow", normalized(ema(flow, n))),
            ("volume_trend", ema(size, n) - ema(size, n * 2)),
            ("relative_risk", normalized(np.log(volatility(ret, n)))),
        ):
            features[f"{key}_{n}"] = np.clip(value, -10, 10)
    result = np.stack(list(features.values()), axis=-1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("特征存在缺失值")
    return list(features), result


@dataclass(frozen=True)
class RiskInputs:
    baskets: dict
    neutral: np.ndarray
    filters: dict
    market: dict


def prepare(panel, predictions):
    lp = np.log(panel.close)
    day = changes(lp, 24)
    week = changes(lp, 168)
    month = changes(lp, 672)
    payments = changes(np.cumsum(panel.funding / panel.open, axis=0), 24)
    expensive = payments < -0.001
    rising = day > np.log(1.1)
    advancing = week > np.log(1.25)
    rapid = (day > np.log(1.2)) | (week > np.log(1.5))
    risk = {
        "off": np.zeros_like(lp, dtype=bool),
        "cost": expensive,
        "rally": rising,
        "strong": advancing,
        "breakout": rising | advancing,
        "shock": rapid,
        "squeeze": rising & expensive,
        "extended": (rising & expensive) | advancing,
        "adverse": (rising | advancing) & expensive,
        "combined": expensive | rapid,
        "positive": week > 0,
    }
    group = np.mean(np.clip(changes(lp, 1), -0.04, 0.04), axis=1, keepdims=True)
    market = np.cumsum(group, axis=0)
    btc = lp[:, [panel.symbols.index("BTCUSDT")]]
    breadth = np.sign(week).mean(1, keepdims=True) + np.sign(month).mean(1, keepdims=True)
    regime = {
        "all": np.ones_like(market),
        "month": (market < ema(market, 672)).astype(float),
        "btc": (btc < ema(btc, 672)).astype(float),
        "breadth": (breadth < 0).astype(float),
        "slow": (np.median(month, axis=1, keepdims=True) < 0).astype(float),
        "tilt": np.clip(-breadth, 0, 1),
        "mix": np.full_like(market, 0.5),
    }
    feature = factors(panel)
    neutral = weights(feature["momentum_carry", 336], 1, "both", 2)
    scores = {
        "ridge": weights(predictions["risk_ridge_48"], 1, "short", 4),
    }
    if "risk_ridge_120" in predictions and "risk" in predictions:
        scores["three"] = np.mean(
            [
                scores["ridge"],
                weights(predictions["risk_ridge_120"], 1, "short", 4),
                weights(predictions["risk"], 1, "short", 4),
            ],
            axis=0,
        )
    scores["skew"] = weights(feature["skew", 672], 1, "short", 4)
    return RiskInputs(scores, neutral, risk, regime)


def staggered(series, first, lag, period, spacing):
    anchor = first - 1 - lag
    if spacing < 1 or period < 1 or period % spacing or not 0 <= anchor < len(series):
        raise ValueError("分批调仓间隔、周期或起点无效")
    rows = np.arange(len(series))
    tick = rows - (rows - anchor) % spacing
    start = np.minimum(rows, anchor)
    total = np.zeros_like(series, dtype=float)
    for delay in range(0, period, spacing):
        total += series[np.maximum(tick - delay, start)]
    return total / (period // spacing)


def protected(data, phase, lag, config):
    interval = config["stride"]
    forecast = config["base"]
    base_period = 6 if forecast == "skew" else 72
    if "entry_hours" in config:
        spacing = config["entry_hours"]
        if spacing != interval:
            raise ValueError("分批调仓需要与决策时间对齐")
        neutral = staggered(data.neutral, phase, lag, 48, spacing)
        short = staggered(data.baskets[forecast], phase, lag, base_period, spacing)
    else:
        neutral = hold(data.neutral, phase, lag, 48)
        short = hold(data.baskets[forecast], phase, lag, base_period)
    weight = hold(data.market[config["regime"]], phase, lag, config["switch"])
    blocked = hold(data.filters[config["filter"]], phase, lag, interval)
    return (1 - weight) * neutral + weight * np.where(blocked, 0.0, short)


def predict(frame, regressor):
    names, data = columns(frame)
    if names != regressor["terms"]:
        raise ValueError("模型特征顺序不一致")
    scale = np.asarray(regressor["scale"])
    beta = np.asarray(regressor["beta"])
    if np.any(scale <= 0) or len(beta) != len(names):
        raise ValueError("回归系数或特征尺度错误")
    inputs = np.clip((data - np.asarray(regressor["mean"])) / scale, -6, 6)
    return normalized(inputs @ beta + regressor["intercept"])


def fitted_inputs(frame, regressor):
    return prepare(frame, {"risk_ridge_48": predict(frame, regressor)})


def strategy(frame, regressor, rule, first, lag):
    return protected(fitted_inputs(frame, regressor), first, lag, rule), rule["stride"]
