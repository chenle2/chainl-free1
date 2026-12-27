from __future__ import annotations

import numpy as np
import pandas as pd

from .directional import hold


def exceeds_net_short(weights, threshold):
    # 总名义敞口不超过一，逐项求和的舍入误差随合约数累积。
    tolerance = np.finfo(np.float64).eps * weights.shape[1]
    return -weights.sum(axis=1, dtype=np.float64) > threshold + tolerance


def short_exposure(panel, period, drop, maximum):
    if period < 1 or not 0 <= drop < 1 or not 0 <= maximum <= 0.25:
        raise ValueError("价格观察期、跌幅或仓位上限无效")
    top = pd.DataFrame(panel.high).rolling(period, min_periods=1).max().to_numpy()
    return np.where(panel.close <= top * (1 - drop), maximum, 0.25)


def constrain(weights, limits, first, lag, interval):
    if weights.shape != limits.shape or interval < 1:
        raise ValueError("每个合约都需要对应的风险上限")
    restriction = hold(limits, first, lag, interval)
    return np.maximum(weights, -restriction)


def limit_reversal(panel, weights, first, lag, rule):
    horizon = rule["period"]
    interval = rule["check"]
    contract = rule["contract_loss"]
    portfolio = rule["portfolio_loss"]
    if horizon < 1 or interval < 1 or weights.shape != panel.close.shape:
        raise ValueError("观察时长、调仓间隔或权重维度有误")
    if not 0 < contract <= 1 or not 0 < portfolio <= 1:
        raise ValueError("反弹情景的损失比例须大于零且不超过一")
    highs = pd.DataFrame(panel.high).rolling(horizon, min_periods=1).max().to_numpy()
    changes = hold(highs / panel.close - 1, first, lag, interval)
    if not np.all(np.isfinite(changes) & (changes >= 0)):
        raise ValueError("价格序列缺失或最高价低于收盘价")
    limit = np.minimum(0.25, contract / np.maximum(1e-9, changes))
    target = np.maximum(weights, -limit)
    exposure = np.maximum(-target * changes, 0).sum(axis=1, keepdims=True)
    scale = np.minimum(1.0, portfolio / np.maximum(exposure, 1e-9))
    return np.where(target < 0, target * scale, target)
