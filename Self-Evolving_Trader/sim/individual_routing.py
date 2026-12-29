from __future__ import annotations

import numpy as np

from .feedback import require
from .reference_selection import window_sum


def flags(values, valid, params):
    require(
        values.ndim == 2
        and valid.shape == values.shape
        and valid.dtype == np.bool_
        and np.isfinite(values[valid]).all(),
        "缺少已完成的参考结果",
    )
    horizon = params["准备天数"]
    embargo = params["隔离"]
    end = np.arange(horizon, values.shape[1]) - embargo
    require(embargo >= 1 and len(end) > 0 and min(end) >= max(params["回看"]), "观察期不足")
    blocked = np.ones((len(values), len(end)), dtype=bool)
    for length in params["回看"]:
        actual = window_sum(np.where(valid, values, 0.0), end, length)
        count = window_sum(valid, end, length)
        blocked &= (actual <= 0) & (count == length)
    return blocked


def variants(families, control):
    pair = tuple(control)
    require(len(set(families)) == len(families) and pair in families, "候选顺序不完整")
    base = families.index(pair)
    options = [(base, 0), (base, 2)]
    options.extend((k, j) for k in range(len(families)) for j in range(3) if (k, j) not in options)
    return options


def individual_routing(blocked, base, options):
    paths = []
    for strategy, mode in options:
        if mode == 0:
            route = np.full(blocked.shape[1], strategy, dtype=np.int64)
        else:
            require(mode in (1, 2), "未知的候选决策")
            mask = blocked[base if mode == 1 else strategy]
            route = np.where(mask, -1, strategy)
        paths.append(route)
    return np.stack(paths)


def fixed_actions(earnings, plan):
    require(
        earnings.ndim == 2
        and plan.ndim == 2
        and earnings.shape[1] == plan.shape[1]
        and np.all(np.isfinite(earnings)),
        "时间或收益不完整",
    )
    require(np.all((plan >= -1) & (plan < earnings.shape[0])), "策略引用不正确")
    value = earnings[np.maximum(0, plan), np.arange(earnings.shape[1])]
    return np.where(plan < 0, 0.0, value).T
