from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .adaptive import indicators
from .basket import load_panel
from .exposure import lots
from .signals import changes, ema, volatility


@dataclass(frozen=True)
class RateMarket:
    panel: object
    volume: np.ndarray
    step: np.ndarray
    minimum: np.ndarray
    min_amount: np.ndarray
    live: np.ndarray


def market(root: Path, start, stop):
    frame = load_panel(root, "1h", start, stop)
    rules = json.loads((root / "quotes.json").read_text())["rules"]
    return from_frame(frame, rules)


def from_frame(frame, rules):
    volume = pd.DataFrame(frame.close * frame.volume).rolling(24, min_periods=24).median().to_numpy()
    return RateMarket(frame, volume, *lots(frame.symbols, rules), np.ones_like(frame.close, dtype=bool))


def factors(frame):
    out = indicators(frame)
    lp = np.log(frame.close)
    ret = changes(lp, 1)
    signed = 2 * frame.buy / np.maximum(frame.volume, 0.00001) - 1
    flow = np.log1p(frame.volume * frame.close)
    for n in (12, 24, 72, 168, 336, 672):
        vol = volatility(ret, n)
        out["return", n] = changes(lp, n)
        out["reversal", n] = (lp - ema(lp, n)) / vol
        out["turnover", n] = ema(flow, n) - ema(flow, n * 2)
        out["efficiency", n] = ema(ret, n) / np.maximum(ema(abs(ret), n), 1e-8)
        out["flow_impact", n] = ema(signed, n) - ema(ret, n) / vol
        out["range", n] = ema(np.log(frame.high / frame.low), n)
        out["skew", n] = ema(np.clip(ret / vol, -5, 5) ** 3, n)
    return out


def weights(values, direction, mode, k):
    if not 1 <= k <= values.shape[-1] or mode == "both" and k * 2 > values.shape[-1]:
        raise ValueError("选币数量超出可交易范围")
    score = direction * values
    ranks = np.argsort(np.argsort(score, axis=-1, kind="stable"), axis=-1, kind="stable")
    longs = (ranks >= score.shape[-1] - k).astype(float)
    shorts = (ranks < k).astype(float)
    if mode == "both":
        return 0.5 * (longs - shorts) / k
    if mode == "long":
        return longs / k
    if mode == "short":
        return -shorts / k
    raise ValueError("未知持仓方式")


def signals(features, rule):
    value = features[rule["factor"], rule["lookback"]]
    return weights(value, rule["direction"], rule["mode"], rule["k"])


def rate_summary(pnl, principal):
    pnl = np.asarray(pnl, dtype=float)
    if not len(pnl) or not np.isfinite(pnl).all():
        raise ValueError("缺少完整结算记录")
    equity = np.r_[principal, principal + np.cumsum(pnl)]
    high = np.maximum.accumulate(equity)
    hourly = float(pnl.sum() / len(pnl))
    daily = pnl[: len(pnl) // 24 * 24].reshape(-1, 24).sum(1)
    return dict(
        hours=len(pnl),
        net=float(pnl.sum()),
        usdt_per_hour=hourly,
        bps_per_hour=hourly * 10000 / principal,
        return_pct=float(pnl.sum() / principal * 100),
        max_dd_pct=float(np.max((high - equity) / high) * 100),
        positive_days=int((daily > 1e-9).sum()),
        days=len(daily),
        worst_day=float(daily.min(initial=0.0)),
    )


def targets(f, first, lag, members, stagger):
    from math import gcd

    raw = np.zeros_like(next(iter(f.values())))
    stride = 0
    for rule in members:
        schedule = rule["stride"]
        interval = schedule // 3 if stagger and schedule >= 24 and schedule % 3 == 0 else schedule
        stride = gcd(stride, interval)
        allocation = signals(f, rule)
        aligned = np.arange(len(raw)) - (first - 1 - lag)
        phases = schedule // interval
        for offset in range(0, schedule, interval):
            rows = np.arange(len(raw)) - (aligned - offset) % schedule
            raw += allocation[rows.clip(0)] / (phases * len(members))
    return raw, stride
