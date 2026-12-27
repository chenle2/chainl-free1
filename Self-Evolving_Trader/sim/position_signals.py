from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import zlib

import numpy as np

from microstructure.positioning import FIELDS
from .basket import readonly
from .net_rate import factors, weights
from .signals import changes, ema, volatility


INTERVALS = (6, 24, 72, 168)


@dataclass(frozen=True)
class PositionData:
    time: np.ndarray
    symbols: tuple
    entries: np.ndarray
    coverage: np.ndarray


def summarize(raw):
    if raw.shape != (288, len(FIELDS)):
        raise ValueError("五分钟持仓数据的维度不符")
    records = raw.reshape(24, 12, -1)
    positive = np.isfinite(records) & (records > 0)
    logs = np.log(np.where(positive, records, 1.0))
    count = positive.sum(axis=1)
    values = np.divide(logs.sum(axis=1), np.maximum(count, 1))
    values[count < 8] = np.nan
    return values, count


def load(path, panel):
    stamps = panel.time
    if panel.seconds != 3600 or stamps[0] % 86400 or len(stamps) % 24:
        raise ValueError("时段必须为完整 UTC 自然日")
    shape = len(stamps), len(panel.symbols), len(FIELDS)
    result = np.full(shape, np.nan, dtype=np.float64)
    valid = np.zeros(shape, dtype=np.uint8)
    with closing(readonly(path)) as db:
        for j, name in enumerate(panel.symbols):
            rows = db.execute(
                """SELECT day,samples FROM readings WHERE symbol=? AND day>=?
                               AND day<=? AND digest!='' ORDER BY day""",
                (name, int(stamps[0]), int(stamps[-1])),
            )
            for day, payload in rows:
                i = (day - stamps[0]) // 3600
                if i % 24:
                    raise ValueError("档案日期未对齐")
                samples = np.frombuffer(zlib.decompress(payload), dtype="<f4").reshape(288, len(FIELDS))
                result[i : i + 24, j], valid[i : i + 24, j] = summarize(samples)
    return PositionData(stamps, panel.symbols, result, valid)


def standardized(value):
    mask = np.isfinite(value)
    count = mask.sum(axis=1, keepdims=True)
    center = np.where(mask, value, 0).sum(axis=1, keepdims=True) / np.maximum(count, 1)
    delta = np.where(mask, value - center, 0.0)
    sigma = np.sqrt((delta**2).sum(axis=1, keepdims=True) / np.maximum(count, 1))
    return np.clip(delta / np.maximum(sigma, 1.0e-7), -3, 3)


def indicators(panel, observed):
    if panel.symbols != observed.symbols or not np.array_equal(panel.time, observed.time):
        raise ValueError("持仓数据与行情时间或顺序不一致")
    qty, value, leaders, share, traders, aggressive = np.moveaxis(observed.entries, 2, 0)
    close = np.log(panel.close)
    ret = changes(close, 1)
    risk = volatility(ret, 144)
    volume = np.log1p(ema(panel.close * panel.volume, 24))
    result = {}
    for key, signal in (
        ("crowding", -traders),
        ("position", share),
        ("leader", leaders),
        ("spread", share - traders),
        ("concentration", share - leaders),
        ("retail_gap", leaders - traders),
        ("turnover", volume - value),
        ("aggressor", aggressive),
    ):
        result[key] = standardized(signal)
    for interval in INTERVALS:
        oi = changes(qty, interval)
        trend = changes(close, interval) / (risk * np.sqrt(interval))
        for key, signal in (
            ("open_interest", oi),
            ("retail", -changes(traders, interval)),
            ("ownership", changes(share, interval)),
            ("gap", changes(share - traders, interval)),
            ("confirmation", trend * oi),
            ("leverage", np.sign(trend) * np.maximum(0, oi)),
        ):
            result[f"{key}_{interval}"] = standardized(signal)
    valid = np.isfinite(observed.entries).all(axis=2)
    active = valid.sum(axis=1, keepdims=True) >= int(np.ceil(0.8 * valid.shape[1]))
    return {k: np.where(active & valid, v, 0.0) for k, v in result.items()}


def combined(panel, observed):
    baseline = factors(panel)
    core = {
        "momentum": baseline["momentum_carry", 336],
        "asymmetry": standardized(baseline["skew", 672]),
        "relative": baseline["relative_trend", 168],
    }
    return core, indicators(panel, observed)


def select(market, signs, rule):
    base = market[rule["base"]]
    signal = base if rule["scale"] == 0 else base + rule["scale"] * signs[rule["feature"]]
    return weights(signal, 1, rule["mode"], rule["k"])


def grid(market, signals):
    cases = [
        ("momentum", "both", 2),
        ("asymmetry", "short", 4),
        ("relative", "long", 4),
    ]
    for base, mode, k in cases:
        for name in signals:
            for scale in (-1.0, -0.5, 0.5, 1.0):
                spec = dict(base=base, mode=mode, k=k, feature=name, scale=scale)
                yield spec, select(market, signals, spec)
