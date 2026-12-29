from __future__ import annotations

import numpy as np

from .feedback import require


def separate(primary, expanded):
    require(primary.ndim == 2 and primary.shape[1] == 2 and primary.shape == expanded.shape, "持仓维度异常")
    unchanged = primary != 0
    require(np.array_equal(primary[unchanged], expanded[unchanged]), "原目标被修改")
    require(not np.any((expanded[:, 0] != 0) & (abs(expanded[:, 0]) == abs(expanded[:, 1]))), "目标重复")
    counts = unchanged.sum(1)
    vacant = np.where((counts == 0)[:, None], expanded, primary)
    alongside = np.where((counts == 1)[:, None], expanded, primary)
    first = vacant.copy()
    first[(counts == 0) & (first[:, 0] != 0), 1] = 0
    return primary.copy(), vacant, alongside, expanded.copy(), first


def vary_costs(base, stressed, environment):
    require(base.shape == stressed.shape == (15,) and 0 <= environment < 6, "执行条件错误")
    require(
        np.array_equal(base[:8], stressed[:8]) and np.array_equal(base[12:], stressed[12:]), "额外参数变化"
    )
    if environment == 1:
        return stressed.copy()
    cfg = base.copy()
    if environment:
        field = {2: 10, 3: 11, 4: 8, 5: 9}[environment]
        cfg[field] = stressed[field]
    return cfg


def attribution(values):
    require(len(values) == 4 and np.isfinite(values).all(), "策略配对不完整")
    reference, vacant, alongside, both = values
    first = ((vacant - reference) + (both - alongside)) * 0.5
    second = ((alongside - reference) + (both - vacant)) * 0.5
    delta = both - reference
    require(np.allclose(first + second, delta, rtol=0, atol=1e-7), "分项与整体变化不符")
    return first, second, delta, both - alongside - vacant + reference


def without(trades, symbols, instrument):
    h, slot = np.nonzero(trades)
    require(
        trades.shape[0] == symbols.shape[0] and (np.abs(trades) <= symbols.shape[1]).all(), "标的维度有误"
    )
    result = trades.copy()
    keep = symbols[h, np.abs(trades[h, slot]) - 1] != instrument
    result[h[~keep], slot[~keep]] = 0
    return result
