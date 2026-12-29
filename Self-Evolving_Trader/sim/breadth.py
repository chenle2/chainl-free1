from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Market:
    ready: np.ndarray
    rising: np.ndarray
    falling: np.ndarray
    flow: np.ndarray


@dataclass(frozen=True)
class Holdings:
    segment: np.ndarray
    direction: np.ndarray
    entry: np.ndarray
    adverse: np.ndarray


def breadth(close, turnover, spans, length, fraction, required):
    if close.ndim != 2 or turnover.shape != (*close.shape, 2):
        raise ValueError("收盘与主动成交数据不一致")
    if not (1 <= required <= close.shape[1] and 0.5 < fraction <= 1 and length > 0):
        raise ValueError("市场宽度参数错误")
    ready = np.zeros((len(close), 1), dtype=bool)
    rising = np.zeros_like(ready)
    falling = np.zeros_like(ready)
    flow = np.full(close.shape, np.nan)
    for first, last in spans:
        if last - first <= length + 1:
            continue
        rows = slice(first + length + 1, last)
        begin = close[first : last - length - 1]
        end = close[first + length : last - 1]
        valid = np.isfinite(begin) & np.isfinite(end) & (begin > 0) & (end > 0)
        count = valid.sum(axis=1, keepdims=True)
        ready[rows] = count >= required
        rising[rows] = ready[rows] & (((end > begin) & valid).sum(axis=1, keepdims=True) >= count * fraction)
        falling[rows] = ready[rows] & (((end < begin) & valid).sum(axis=1, keepdims=True) >= count * fraction)
        amounts = turnover[first + length : last - 1]
        available = np.isfinite(amounts).all(axis=2) & (amounts >= 0).all(axis=2)
        flow[rows] = np.where(available, amounts[:, :, 1] - amounts[:, :, 0], np.nan)
    return Market(ready, rising, falling, flow)


def holdings(decisions, prices, trades):
    if len(prices) != len(decisions) or np.any(np.diff(decisions) <= 0) or np.any(np.diff(trades[:, 0]) < 0):
        raise ValueError("订单或调仓时点顺序错误")
    segment = np.zeros(prices.shape, dtype=np.int64)
    direction = np.zeros_like(segment)
    entry = np.zeros_like(prices, dtype=float)
    for j in range(prices.shape[1]):
        events = trades[trades[:, 1] == j]
        if not len(events):
            continue
        index = np.searchsorted(events[:, 0], decisions, side="left")
        qty = np.r_[0.0, np.cumsum(events[:, 3])][index]
        active = abs(qty) > 1.0e-8
        opened = events[:, 2] == 0.0
        sequence = np.r_[0, np.cumsum(opened)][index]
        if np.any(active & (sequence == 0)):
            raise ValueError("缺少开仓成交")
        segment[:, j] = np.where(active, sequence, 0)
        direction[:, j] = np.where(active, np.sign(qty), 0)
        entry[:, j] = np.where(active, np.r_[0.0, events[opened, 4]][sequence], 0.0)
    valid = np.isfinite(prices) & (prices > 0.0)
    adverse = valid & ((prices - entry) * direction < 0.0)
    return Holdings(segment, direction, entry, adverse)


def decisions(market, held, rule):
    short = held.direction < 0
    bought = market.flow > 0
    if rule == 5:
        return market.rising & bought
    stress = market.ready & held.adverse
    if rule in (1, 6):
        hit = short & market.rising & bought & stress
    elif rule == 2:
        hit = short & market.rising
    elif rule == 3:
        hit = short & bought & stress
    elif rule == 4:
        hit = stress & (
            (short & market.rising & bought) | ((held.direction > 0) & market.falling & (market.flow < 0))
        )
    else:
        raise ValueError("未指定持仓规则")
    last = np.maximum.accumulate(np.where(hit, held.segment, 0), axis=0)
    return (last > 0) & (last == held.segment)
