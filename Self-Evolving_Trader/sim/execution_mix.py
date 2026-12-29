from __future__ import annotations

import math
from itertools import permutations

import numpy as np

from .feedback import require
from .leveraged_day import quote


def switched(before, after, bits):
    require(before.shape == after.shape == (15,) and (0 <= bits < 16), "执行预算或因素错误")
    fields = [8, 10, 11, 9]
    equal = np.ones(15, dtype=bool)
    equal[fields] = False
    np.testing.assert_array_equal(before[equal], after[equal])
    config = before.copy()
    for i, field in enumerate(fields):
        if bits & (1 << i):
            config[field] = after[field]
    return config


def increment(values, n):
    require(values.shape[0] == 1 << n and np.isfinite(values).all(), "因素组合存在缺失")
    effects = np.zeros((n, *values.shape[1:]))
    for order in permutations(range(n)):
        b = 0
        for i in order:
            following = b | (1 << i)
            effects[i] += values[following] - values[b]
            b = following
    effects /= math.factorial(n)
    np.testing.assert_allclose(effects.sum(0), values[-1] - values[0], rtol=0, atol=1e-6)
    return effects


def schedule_capacity(bars, side, units, tick, config, budget, grace):
    begin = int(config[8])
    slippage, part, drift = config[11:14]
    require(
        side in (-1, 1) and 0 < begin <= begin + grace < len(bars) and 0 < part <= 1 and budget > 0,
        "计划参数有误",
    )
    step, qty_min, notional_min = units
    reference = bars[begin - 1, 0]
    require(reference > 0 and step > 0 and tick > 0, "交易单位不齐")
    qty = math.floor(budget / (reference * (1 + drift) * step) + 1e-9) * step
    limit = (
        math.floor(reference * (1 + drift) / tick + 1e-10) * tick
        if side > 0
        else math.ceil(reference * (1 - drift) / tick - 1e-10) * tick
    )
    remain = qty
    available = budget
    fills = []
    amounts = []
    constraints = []
    for minute in range(begin, begin + grace + 1):
        price, volume = quote(bars[minute], side, tick, slippage)
        cap = math.floor(volume * part / step + 1e-9) * step
        issue = "可成交"
        if remain < step * 1e-7:
            actual = 0.0
            issue = "已足量"
        elif not 0 < price < np.inf or (price - limit) * side > 0:
            actual = 0.0
            issue = "限价"
        else:
            size = min(remain, cap, math.floor(available / (price * step) + 1e-9) * step)
            actual = (
                size if size >= qty_min and size * min(price, reference) >= notional_min * 1.0002 else 0.0
            )
            if not actual:
                issue = "交易单位或金额"
            elif size < remain - step * 1e-7:
                issue = "首笔量限制" if minute == begin else "未足量"
        fills.append(actual)
        amounts.append(price * actual)
        constraints.append(issue)
        remain -= actual
        available -= actual * price
    require(sum(fills) <= qty + 1e-7 and sum(amounts) <= budget + 1e-7, "重复分配成交预算")
    return [
        budget,
        reference,
        qty,
        limit,
        constraints[0],
        fills[0],
        amounts[0],
        sum(fills),
        sum(amounts),
        sum(q > 0 for q in fills),
    ]
