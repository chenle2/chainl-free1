from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class EntryContext:
    ready: np.ndarray
    risk: np.ndarray


def trailing(x, count):
    return np.lib.stride_tricks.sliding_window_view(x, count, axis=0)


def observe(close, sell, buy, orders, length, threshold):
    if close.ndim != 2 or not close.shape == sell.shape == buy.shape == orders.shape:
        raise ValueError("行情与方向矩阵维度不一致")
    if length not in (1, 6, 24) or not 0.0 < threshold < 5.0:
        raise ValueError("观察参数不符合研究范围")
    rows, cols = orders.shape
    ready = np.zeros((rows, cols), dtype=bool)
    risk = np.zeros((13, rows, cols), dtype=bool)
    if rows <= 25:
        return EntryContext(ready, risk)
    log = np.log(np.where(np.isfinite(close) & (close > 0.0), close, np.nan))
    move = np.diff(log, axis=0)
    rms = np.sqrt(np.mean(trailing(move, 24)[:-1] ** 2, axis=2))
    valid_volumes = (sell >= 0.0) & (buy >= 0.0) & np.isfinite(sell) & np.isfinite(buy)
    turnover = np.where(valid_volumes, sell + buy, np.nan)
    history = trailing(turnover, 24)[1:-1]
    normal = np.median(history, axis=2)
    difference = log[24:-1] - log[24 - length : -1 - length]
    sign = np.sign(orders[25:])
    active = (buy[24:-1] - sell[24:-1]) * sign
    valid = (
        np.isfinite(rms)
        & (rms > 0.0)
        & np.isfinite(normal)
        & (normal > 0.0)
        & np.isfinite(active)
        & np.isfinite(sign)
        & np.isfinite(difference)
    )
    peers = valid.sum(axis=1, keepdims=True)
    scale = np.where(valid, rms, 1.0)
    trend = np.where(valid, difference / (scale * np.sqrt(length)), 0.0)
    middle = np.ma.median(np.ma.array(trend, mask=~valid), axis=1).filled(0.0)[:, None]
    breadth = np.sign(trend).sum(axis=1, keepdims=True) / np.maximum(1, peers)
    reference = middle * sign
    against = reference < -threshold
    pressure = active < 0.0
    weak = trend * sign < -threshold
    extreme = (move[23:-1] * sign / scale) < -1.5
    high = turnover[24:-1] > 2.0 * normal
    behind = (trend - middle) * sign < -threshold
    broad = breadth * sign < -0.4
    wide = abs(trend - middle) > 1.5
    eligible = valid & (peers >= max(1, int(np.ceil(0.8 * cols))))
    ready[25:] = eligible
    for i, mask in enumerate(
        (
            against & pressure,
            against,
            pressure,
            weak,
            against & weak,
            weak & pressure,
            extreme,
            high & pressure,
            behind,
            broad,
            wide,
            against | pressure,
        ),
        1,
    ):
        risk[i, 25:] = eligible & mask
    return EntryContext(ready, risk)


def multiplier(context, mode, reverse):
    if mode <= 0 or mode >= len(context.risk):
        raise ValueError("未指定有效的入场规则")
    reduce = context.risk[mode] ^ bool(reverse)
    return np.where(context.ready & ~reduce, 1.0, 0.5)
