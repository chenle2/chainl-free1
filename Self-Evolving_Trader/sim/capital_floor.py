from __future__ import annotations

import numpy as np

from .feedback import require


def minimum_budget(ranges, lots, clock, buffer):
    require(buffer >= 1 and ranges.shape[0] == lots.shape[0], "最低数量配置无效")
    floor = np.full(len(clock), np.nan)
    for j, (a, b) in enumerate(ranges):
        valid = lots[j, 2]
        require(np.isfinite(valid).all() and (valid >= 0).all(), "最小成交额异常")
        floor[a:b] = valid.min() * buffer
    require(np.isfinite(floor).all(), "交易单位时间覆盖不全")
    return floor


def trapped(ledger, minimum, future, initial, fraction, nominal):
    require(
        len(ledger) == len(minimum) == len(future) and 0 <= fraction <= 1 and nominal > 0, "余额检测范围无效"
    )
    balances = ledger[:, 1]
    require(np.all(balances > 0), "只评估已结清日期")
    available = np.minimum(balances, initial) + fraction * np.maximum(0.0, balances - initial)
    indices = np.flatnonzero(available[:-1] * nominal < minimum[1:])
    if not len(indices):
        return -1, 0, 0, 0.0
    i = int(indices[0])
    require(
        not ledger[i + 1 :, 5].any() and np.allclose(balances[i + 1 :], balances[i], rtol=0, atol=1e-8),
        "预算不足后出现成交或资金变化",
    )
    return (
        i,
        int(future[i + 1 :].sum()),
        int(ledger[i + 1 :, 15].sum()),
        float(minimum[i + 1] - available[i] * nominal),
    )
