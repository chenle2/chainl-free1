from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .signals import changes


@dataclass(frozen=True)
class Context:
    clock: np.ndarray
    names: tuple[str, ...]
    labels: tuple[str, ...]
    matrix: np.ndarray
    regime: np.ndarray
    returns: np.ndarray
    relative: np.ndarray
    risk: np.ndarray
    imbalance: np.ndarray
    activity: np.ndarray
    premium: np.ndarray
    interest: np.ndarray
    accounts: np.ndarray
    size_spread: np.ndarray
    external: np.ndarray
    availability: np.ndarray
    funding: np.ndarray


LEVELS = ("下跌", "震荡", "上涨")
STATES = tuple(s + v for v in (" · 常态波动", " · 高波动") for s in LEVELS)


def mean(x, period):
    return pd.DataFrame(x).rolling(period, min_periods=1).mean().to_numpy().reshape(x.shape)


def rms(x, period):
    return np.sqrt(np.maximum(1.0e-10, mean(x * x, period)))


def signals(frame, external):
    n, m = frame.close.shape
    if frame.seconds != 3600 or not np.all(np.diff(frame.time) == 3600) or m < 4:
        raise ValueError("市场状态需要连续小时行情")
    if not (np.isfinite(frame.close).all() and (frame.close > 0.0).all() and np.all(frame.volume >= 0)):
        raise ValueError("市场价格或成交量无效")
    if external.shape != (n, m, 4) or len(frame.symbols) != m or len(set(frame.symbols)) != m:
        raise ValueError("外部交易因素的时点或合约顺序无效")
    price = np.log(frame.close)
    ret = changes(price, 1)
    move = np.clip(ret, -0.2, 0.2)
    individual = rms(move, 168)
    market = np.median(move, axis=1)
    volatility = rms(market, 168)
    risk = rms(market, 12) / volatility
    trade = frame.volume * frame.close
    imb = (2 * frame.buy - frame.volume) * frame.close
    active = mean(imb, 6) / np.maximum(1.0, mean(trade, 6))
    shock = np.log1p(mean(trade, 6)) - np.log1p(mean(trade, 72))
    payments = mean(frame.funding / frame.open, 24) * 24.0e4
    btc = frame.symbols.index("BTCUSDT")
    surface = {}
    for h in (3, 6, 24, 72):
        change = changes(price, h)
        surface[f"market_{h}"] = np.median(change, axis=1) / (volatility * math.sqrt(h))
        surface[f"breadth_{h}"] = (change > 0).mean(1) - 0.5
        surface[f"btc_{h}"] = change[:, btc] / (individual[:, btc] * math.sqrt(h))
        surface[f"dispersion_{h}"] = np.std(np.clip(change, -0.25, 0.25), axis=1)
    surface.update(
        relative_risk=risk,
        market_vol=volatility,
        common_vol=np.median(individual, axis=1),
        tails=np.mean(abs(move) > 2 * individual, axis=1),
        aggression=np.median(active, axis=1),
        acceleration=np.median(shock, axis=1),
        volume_concentration=trade.max(1) / np.maximum(1, trade.sum(1)),
        funding=np.median(payments, axis=1),
        funding_dispersion=np.std(np.clip(payments, -100, 100), axis=1),
    )
    known = np.isfinite(external)
    supported = known.sum(1) >= np.ceil(0.8 * m)
    clean = np.where(known & supported[:, None, :], external, 0.0)
    for j, label in enumerate(("basis", "interest", "accounts", "position_gap")):
        surface[label] = np.median(clean[:, :, j], axis=1)
        surface[label + "_dispersion"] = clean[:, :, j].std(axis=1)
    trend = surface["market_24"]
    broad = surface["breadth_24"]
    state = np.ones(n, dtype=int)
    state[(trend < -0.75) & (broad <= -0.1)] = 0
    state[(trend > 0.75) & (broad >= 0.1)] = 2
    state += 3 * (risk > 1.35)
    x = np.column_stack(list(surface.values()))
    if not np.all(np.isfinite(x)):
        raise ValueError("市场特征含无效值")
    momentum = changes(price, 24) / np.maximum(1.0e-5, individual * np.sqrt(24.0))
    alpha = momentum - np.median(momentum, axis=1, keepdims=True)
    return Context(
        frame.time,
        tuple(frame.symbols),
        tuple(surface),
        x,
        state,
        ret,
        alpha,
        individual,
        active,
        shock,
        clean[:, :, 0],
        clean[:, :, 1],
        clean[:, :, 2],
        clean[:, :, 3],
        supported,
        known & supported[:,None,:],
        payments,
    )


def recent_observations(index, position, panel):
    if index.shape != panel.close.shape or position.shape != (*index.shape, 6):
        raise ValueError("需按合约及原始时点对齐持仓与指数")
    basis = 1.0e4 * (panel.close / np.where(index > 0, index, np.nan) - 1.0)
    open_interest = np.full_like(basis, np.nan)
    open_interest[24:] = 100.0 * np.expm1(position[24:, :, 0] - position[:-24, :, 0])
    accounts = position[:, :, 4]
    gap = position[:, :, 3] - accounts
    values = np.stack([basis, open_interest, accounts, gap], axis=2)
    return np.clip(values, [-500.0, -100.0, -4.0, -4.0], [500.0, 200.0, 4.0, 4.0])


def labels(panel, active, first, lag, horizon):
    if lag < 1 or first < 169 + lag or horizon < 1:
        raise ValueError("信号预热或预测区间不足")
    begin = np.arange(first, len(panel.time) - horizon)
    end = begin + horizon
    samples = begin - 1 - lag
    total = panel.funding.cumsum(axis=0)
    result = (panel.open[end] - panel.open[begin] - total[end] + total[begin]) / panel.open[begin]
    reward = np.where(active[begin], np.clip(result, -0.95, 0.95), 0.0).mean(1)
    return samples, begin, end, reward


def describe(context, slot):
    if not 168 <= slot < len(context.clock):
        raise ValueError("状态判断至少需要一周预热")
    data = dict(zip(context.labels, context.matrix[slot].tolist()))
    return dict(
        asof=int(context.clock[slot]) + 3600,
        regime=STATES[context.regime[slot]],
        trend=data["market_24"],
        breadth=data["breadth_24"] + 0.5,
        volatility_ratio=data["relative_risk"],
        impulse=data["market_6"],
        flow=data["aggression"],
        funding=data["funding"],
        interest=data["interest"] if context.external[slot, 1] else None,
        basis=data["basis"] if context.external[slot, 0] else None,
        external=int(context.external[slot].sum()),
    )
