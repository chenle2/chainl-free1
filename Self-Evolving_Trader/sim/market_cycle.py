from __future__ import annotations

import numpy as np
import pandas as pd

from .directional import hold
from .market_recovery import trigger


def regimes(closes, dates, requested):
    if len(dates) != len(closes) or not np.all(np.diff(dates) == 3600) or not np.all(closes > 0):
        raise ValueError("市场基准的价格或日期无效")
    index = np.searchsorted(dates, requested)
    if index[-1] >= len(dates) or index[0] < 200 * 24 or not np.array_equal(dates[index], requested):
        raise ValueError("不足 200 天的市场历史或时间轴不一致")
    price = pd.Series(closes)
    short = price.rolling(50 * 24).mean().to_numpy()
    result = {}
    for span in (60, 90, 120, 180, 200):
        history = span * 24
        sma = price.rolling(history).mean().to_numpy()
        high = price.rolling(history).max().to_numpy()
        reference = price.shift(history).to_numpy()
        result["sma", span] = (closes < sma)[index, None]
        result["falling", span] = ((closes < sma) & (short < sma))[index, None]
        result["loss", span] = (closes < reference * 0.85)[index, None]
        result["drawdown", span] = (closes < high * 0.75)[index, None]
    return result


def baskets(panel, data, first, lag):
    neutral = hold(data.neutral, first, lag, 48)
    squeezed = hold(data.filters["squeeze"], first, lag, 6)
    rank = hold(data.baskets["ridge"], first, lag, 72)
    short = np.where(squeezed, 0.0, rank)
    skew = hold(data.baskets["skew"], first, lag, 6)
    index = np.full_like(neutral, 1 / len(panel.symbols))
    event = hold(trigger(panel, 24, 0.08, 72), first, lag, 6)
    mixed = (short + neutral) * 0.5
    return dict(
        defensive=np.where(event, index, mixed),
        balanced=np.where(event, index, neutral),
        mix=mixed,
        neutral=neutral,
        short=short,
        skew=skew,
        market_short=-index,
        cash=np.zeros_like(index),
        market_long=index,
    )


def switch(choices, phases, rule, first, lag):
    state = hold(phases[rule["criterion"], rule["period"]], first, lag, rule["rebalance"])
    return np.where(state, choices[rule["bear"]], choices[rule["normal"]]), state[:, 0]


def strategies(choices, regimes, first, lag):
    for (criterion, period), signal in regimes.items():
        for interval in (24, 72):
            selected = hold(signal, first, lag, interval)
            for normal in ("defensive", "balanced"):
                for bear in ("mix", "short", "skew", "market_short", "cash"):
                    rule = dict(
                        criterion=criterion, period=period, normal=normal, bear=bear, rebalance=interval
                    )
                    yield rule, np.where(selected, choices[bear], choices[normal])
