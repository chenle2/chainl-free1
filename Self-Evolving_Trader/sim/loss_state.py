from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .feedback import require


def context(clock, prices, names, at):
    require(clock.ndim == 1 and len(clock) == len(prices) == len(names) and at >= 26, "缺少已结束的历史小时")
    window = prices[at - 26 : at - 1]
    ids = names[at - 26 : at - 1]
    current = (ids == ids[0]).all(0) & np.all(np.isfinite(window) & (window > 0), axis=0)
    if current.sum() < 12:
        return np.full(6, np.nan)
    delta = np.diff(np.log(window[:, current]), axis=0)
    ret = delta.sum(axis=0)
    recent = delta[-6:].sum(0)
    return np.asarray(
        [
            np.median(delta[-1]),
            np.median(recent),
            np.median(ret),
            np.median(abs(ret - np.median(ret))),
            np.mean(recent > 0),
            np.median(np.sqrt((delta * delta).mean(axis=0))),
        ]
    )


def before_loss(day, prior, market, hour):
    require(day > 0 and 0 <= hour < 24 and prior.shape == (9,) and market.shape == (6,), "小时条件错位")
    peak, worst, cash, fee, funding, entered, closed, nominal, protection = prior
    require(peak >= -1e-6 and worst >= -1e-6 and entered >= 0 and nominal >= 0, "历史状态异常")
    x = np.array(
        [
            peak / day,
            worst / day,
            cash / day,
            fee / day,
            funding / day,
            entered,
            closed,
            nominal / day,
            protection,
            np.cos(2 * np.pi * hour / 24),
            np.sin(2 * np.pi * hour / 24),
            hour / 24,
        ]
    )
    return np.r_[x, market]


@dataclass(frozen=True)
class PenaltyModel:
    size: int
    known: int
    offset: float
    center: np.ndarray
    scale: np.ndarray
    coefficient: np.ndarray

    def predict(self, x):
        data = np.where(np.isfinite(x), x, self.center)
        return self.offset + (data - self.center) / self.scale @ self.coefficient


def fit(day, features, difference, eligible, start, params):
    end = start - params["隔离日"] * 86400
    opening = end - params["模型天数"] * 86400
    indexes = np.flatnonzero((day >= opening) & (day + 86400 <= end) & eligible)
    if len(indexes) < params["样本数"]:
        return None
    times = day[indexes]
    require(len(np.unique(times)) == len(times) and times.max() + 86400 <= end, "重复或过早使用历史记录")
    x = features[indexes]
    target = difference[indexes]
    require(np.isfinite(target).all(), "成熟标签缺失")
    good = np.isfinite(x)
    center = np.where(good, x, 0).sum(0) / np.maximum(1, good.sum(0))
    raw = np.where(good, x, center)
    scale = np.maximum(raw.std(0), 1e-8)
    z = (raw - center) / scale
    mean = float(target.mean())
    penalty = params["正则"] * np.eye(z.shape[1])
    coefficient = np.linalg.solve(z.T @ z + penalty, z.T @ (target - mean))
    return PenaltyModel(len(indexes), int(times.max()) + 86400, mean, center, scale, coefficient)


def decisions(x, model, params):
    low = x[0] <= params["低峰值"]
    danger = x[1] >= params["风险阈值"]
    estimated = float(model.predict(x)) if model else None
    tight = estimated is not None and estimated > params["预测阈值"]
    main = low and danger
    return np.array(
        [False, True, main, low, danger, not main, tight, tight and danger], dtype=bool
    ), estimated
