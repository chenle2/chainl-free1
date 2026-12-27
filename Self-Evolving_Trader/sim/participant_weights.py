from __future__ import annotations

import math

import numpy as np


def priorities(large_positions, all_accounts, include_large, previous, preference):
    large = np.asarray(large_positions, dtype=np.float64)
    accounts = np.asarray(all_accounts, dtype=np.float64)
    held = np.asarray(previous, dtype=np.float64)
    if (
        large.shape != accounts.shape
        or accounts.shape != held.shape
        or accounts.ndim != 1
        or len(accounts) < 8
    ):
        raise ValueError("持仓多空比与候选池顺序或样本数不一致")
    if not all(np.all(np.isfinite(x) & (x > 0)) for x in (large, accounts)):
        raise ValueError("缺少有效的多空比")
    if type(include_large) is not bool or not math.isfinite(preference) or preference < 0:
        raise ValueError("持仓来源或保留幅度无效")
    if (
        not np.isin(held, [-0.125, 0, 0.125]).all()
        or np.count_nonzero(held) not in (0, 8)
        or held.sum() != 0.0
    ):
        raise ValueError("上一轮的候选权重不匹配")
    rate = -np.log(accounts)
    if include_large:
        rate += np.log(large)
    deviation = rate.std()
    result = np.zeros_like(accounts)
    if deviation < 1.0e-9:
        return result
    scores = (rate - rate.mean()) / deviation
    for sign in (-1, 1):
        adjusted = sign * scores + preference * (sign * held > 0)
        order = np.lexsort((-sign * np.arange(len(held)), -adjusted))
        available = order[result[order] == 0.0]
        result[available[:4]] = sign / 8.0
    return result


def compose(symbols, observations, include_large, previous, preference):
    if (
        len(set(symbols)) != len(symbols)
        or set(previous) != set(symbols)
        or set(observations) != set(symbols)
    ):
        raise ValueError("持仓指标与上一轮的合约名单不一致")
    compare = priorities(
        [observations[s]["large"] for s in symbols],
        [observations[s]["accounts"] for s in symbols],
        include_large,
        [previous[s] for s in symbols],
        preference,
    )
    return dict(zip(symbols, compare.tolist()))
