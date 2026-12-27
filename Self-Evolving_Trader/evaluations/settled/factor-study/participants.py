from __future__ import annotations

import numpy as np
import pandas as pd

from sim.position_signals import standardized
from sim.signals import changes, volatility


GROUPS = ("flow", "interest", "basis", "accounts")
WINDOWS = (6, 24, 72)


def rolling_sum(values, hours):
    series = pd.DataFrame(values)
    return series.rolling(hours, min_periods=hours).sum().to_numpy()


def mean_price_gap(values, hours):
    return pd.DataFrame(values).rolling(hours, min_periods=(hours * 5 + 5) // 6).mean().to_numpy()


def relative(values, valid):
    use = valid & np.isfinite(values)
    enough = use.sum(axis=1, keepdims=True) >= int(np.ceil(use.shape[1] * 0.8))
    return standardized(np.where(use & enough, values, np.nan))


def columns(panel, positioning, index, active):
    if positioning.shape != (*panel.close.shape, 6) or index.shape != panel.close.shape:
        raise ValueError("持仓指标、指数和合约行情的维度不一致")
    if active.shape != index.shape or panel.seconds != 3600:
        raise ValueError("合约可交易区间与小时行情不一致")
    oi, notional, leaders, ownership, traders, _ = np.moveaxis(positioning, 2, 0)
    price = np.log(panel.close)
    risk = volatility(changes(price, 1), 168)
    volume = panel.volume * panel.close
    signed = (2 * panel.buy - panel.volume) * panel.close
    gap = np.log(panel.close / np.where(index > 0, index, np.nan))
    gap = np.where(active & (abs(gap) <= 0.25), gap, np.nan)
    blocks = {key: {} for key in GROUPS}
    for hours in WINDOWS:
        money = rolling_sum(volume, hours)
        buys = rolling_sum(signed, hours)
        imbalance = buys / np.where(money > 0, money, np.nan)
        move = np.clip(changes(price, hours) / (risk * np.sqrt(hours)), -4, 4)
        active_move = relative(imbalance, active)
        change = changes(oi, hours)
        premium = mean_price_gap(gap, hours)
        for group, name, value in (
            ("flow", "turnover_imbalance", imbalance),
            ("flow", "flow_surprise", active_move * np.maximum(0, -active_move * move)),
            ("flow", "flow_without_move", active_move / (1.0 + abs(move))),
            ("interest", "quantity", change),
            ("interest", "quantity_trend", move * change),
            ("interest", "trading_ratio", np.log(np.maximum(money, 1)) - notional),
            ("basis", "spread", premium),
            ("basis", "spread_change", changes(premium, hours)),
            ("basis", "scaled_spread", premium / risk),
            ("accounts", "retail", changes(traders, hours)),
            ("accounts", "large_position", changes(ownership, hours)),
            ("accounts", "owner_difference", changes(ownership - leaders, hours)),
        ):
            blocks[group][f"{name}_{hours}"] = relative(value, active)
    keys = []
    labels = []
    entries = []
    for group in GROUPS:
        for name, matrix in blocks[group].items():
            keys.append(group)
            labels.append(name)
            entries.append(matrix)
    result = np.stack(entries, axis=-1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("交易因素中存在无效值")
    return keys, labels, result
