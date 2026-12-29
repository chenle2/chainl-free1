from __future__ import annotations

import numpy as np

from .feedback import require
from .overnight_cash import reconcile


def trace_difference(primary, trial, cash, target):
    old, first = primary
    new, second = trial
    require(len(old) == len(new) == 2, "两日对照长度异常")
    a = reconcile(old, cash, target, True)
    b = reconcile(new, cash, target, True)
    if len(first) and len(second):
        require(int(first[0, 0]) == int(second[0, 0]), "跨日决策之前已改变入场时点")
    identical = np.array_equal(first, second)
    cols = [2, 3, 4, 5, 6, 13, 19]
    changes = new[:, cols] - old[:, cols]
    gross, fee, funding, _, _, effect, wealth = changes.sum(0)
    require(abs(effect - wealth) < 1e-6 and abs(gross - fee - funding - effect) < 1e-6, "持仓延续增量有误")
    require(not identical or abs(effect) < 1e-7, "相同操作计入收益改变")
    require(abs(new[0, 20] - new[1, 21]) < 1e-7 and old[0, 20] == 0, "隔夜未平名义金额有误")
    return [
        int(not identical),
        new[0, 20],
        new[0, 22],
        old[:, 13].sum(),
        new[:, 13].sum(),
        effect,
        gross,
        fee,
        funding,
        changes[0, 5],
        changes[1, 5],
        changes[0, 6],
        changes[1, 6],
        changes[1, 3],
        a[0],
        b[0],
        old[:, 19].min(),
        new[:, 19].min(),
        old[1, 5],
        new[1, 5],
        old[1, 7],
        new[1, 7],
    ]
