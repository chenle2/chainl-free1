from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .feedback import require


@dataclass(frozen=True)
class Trades:
    month: np.ndarray
    opened: np.ndarray
    closed: np.ndarray
    returns: np.ndarray
    inputs: np.ndarray


@dataclass(frozen=True)
class Model:
    count: int
    latest: int
    intercept: float
    average: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    bound: float

    def estimate(self, x):
        values = np.where(np.isfinite(x), x, self.average)
        z = np.clip((values - self.average) / self.scale, -self.bound, self.bound)
        return self.intercept + z @ self.coef


def fit(trades, month, start, lookback, delay, minimum, alpha, bound, cap, with_time):
    valid = (trades.month >= month - lookback) & (trades.month < month) & (trades.closed <= start - delay)
    if valid.sum() < minimum:
        return None
    opened, closed = trades.opened[valid], trades.closed[valid]
    require(np.all(opened <= closed) and delay > 0 and alpha > 0, "交易结算时间或训练参数异常")
    x = trades.inputs[valid]
    y = np.clip(trades.returns[valid], -cap, cap)
    require(np.isfinite(y).all(), "已平仓收益缺失")
    _, inverse, counts = np.unique(opened, return_inverse=True, return_counts=True)
    weight = 1.0 / counts[inverse]
    weight /= weight.sum()
    if with_time:
        duration = np.maximum(1.0 / 60, (closed - opened) / 3600)
        y = y - duration * (weight @ y) / (weight @ duration)
    available = np.isfinite(x)
    mass = weight @ available
    mean = (weight @ np.where(available, x, 0.0)) / np.where(mass > 0.0, mass, 1.0)
    delta = np.where(available, x - mean, 0.0)
    std = np.sqrt(weight @ (delta * delta))
    scale = np.where(std > 1e-9, std, 1.0)
    z = np.clip(delta / scale, -bound, bound)
    mu = weight @ z
    z -= mu
    gram = (z.T * weight) @ z + alpha * np.eye(x.shape[1])
    coef = np.linalg.solve(gram, z.T @ ((y - weight @ y) * weight))
    intercept = float(weight @ y - mu @ coef)
    require(np.isfinite(coef).all() and np.isfinite(intercept), "拟合结果无效")
    return Model(len(y), int(closed.max()), intercept, mean, scale, coef, bound)


def shift(x, n):
    out = np.full_like(x, np.nan, dtype=float)
    out[n:] = x[:-n]
    return out


def trailing(x, n):
    result = np.full_like(x, np.nan, dtype=float)
    if len(x) >= n:
        result[n - 1 :] = np.lib.stride_tricks.sliding_window_view(x, n, axis=0).sum(axis=-1)
    return result


def ratio(a, b):
    valid = np.isfinite(a) & np.isfinite(b) & (b > 0)
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=valid)


def factors(target, tape, observed, minute):
    require(tape.shape[:3] == (len(target), 60, target.shape[1]) and 0 < minute < 15, "开仓前信息区间无效")
    require(observed.shape[:2] == (len(target) + 24, target.shape[1]), "持仓历史未对齐")
    side = np.sign(target)
    level = abs(target)
    book = {
        "方向": side,
        "强度": level,
        "强度变化": level - shift(level, 1),
        "过去六次同向": trailing(side, 6) * side,
    }
    prior = shift(tape[:, -1, :, 0], 1)
    close = np.log(np.where(prior > 0, prior, np.nan))
    last = tape[:, minute - 1, :, 0]
    gross = tape[:, :minute, :, 3:5].sum(axis=1)
    book["盘初价格"] = (np.log(np.where(last > 0, last, np.nan)) - close) * side
    book["盘初主动买卖"] = ratio(gross[:, :, 1] - gross[:, :, 0], gross.sum(2)) * side
    flow = shift(tape[:, :, :, 3:5].sum(axis=1), 1)
    amount = flow.sum(2)
    change = close - shift(close, 1)
    book["小时成交额"] = np.log1p(np.maximum(0.0, amount))
    book["盘初成交放量"] = ratio(gross.sum(2), trailing(amount, 6) * (minute / 360))
    book["日内波动率"] = np.sqrt(trailing(change * change, 24) / 24)
    for n in (1, 6, 24):
        move = close - shift(close, n)
        center = np.ma.median(np.ma.masked_invalid(move), axis=1).filled(np.nan)[:, None]
        book[f"市场方向{n}"] = center * side
        book[f"相对价格{n}"] = (move - center) * side
        book[f"主动买卖{n}"] = ratio(trailing(flow[:, :, 1] - flow[:, :, 0], n), trailing(amount, n)) * side
    price_count = len(book)
    for j, label in ((0, "持仓量"), (2, "大户账户比"), (3, "大户持仓比"), (4, "市场账户比")):
        latest = observed[24:, :, j]
        if j:
            book[label] = latest * side
        for n in (6, 24):
            book[f"{label}变化{n}"] = (latest - observed[24 - n : -n, :, j]) * (side if j else 1)
    return np.stack(list(book.values()), axis=2), list(book), price_count
