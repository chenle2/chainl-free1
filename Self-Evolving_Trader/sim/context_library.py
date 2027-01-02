from __future__ import annotations

import numpy as np

from .feedback import require
from .market_opportunity import directional_inputs
from .monthly_entry import ratio, shift, trailing


def positive_log(x):
    return np.log(np.where((x > 0) & np.isfinite(x), x, np.nan))


def history_sum(x, period, indices):
    return trailing(x, period)[indices]


def enrich(clock, tape, marks, market, signal, blocked, position, aux, position_fields, spec):
    m = spec["确认"]
    n, width = signal.shape
    require(
        m == 12
        and n >= 26
        and len(position_fields) == position.shape[2]
        and position.shape[:2] == signal.shape,
        "决策窗口变化",
    )
    x, eligible, safe, labels, _ = directional_inputs(
        clock, tape, marks, market, signal, blocked, m, spec["偏移"], 0.12
    )
    signs = np.array([-1.0, 1.0])
    fields = {}
    groups = {}

    def add(key, v, signed, group):
        require(key not in labels and key not in fields and v.shape == (n, width), "因子维度或标识错误")
        fields[key] = np.where(np.isfinite(v), v, np.nan)[:, :, None] * (signs if signed else np.ones(2))
        groups.setdefault(group, []).append(key)

    groups["基础"] = labels
    for k, key in enumerate(position_fields):
        add(key, position[:, :, k], k in (2, 3, 4, 5, 6, 9, 10, 11, 13), "持仓")
    premium, index, cash = aux
    ix = 168 + np.arange(n)
    require(all(len(v) >= n + 168 and v.shape[1] == width for v in aux), "外部市场缺少时间或合约")
    prior = positive_log(shift(tape[:, -1, :, 0], 2))
    prem = premium[:, :, 3]
    spot = positive_log(cash[:, :, 3])
    total, buy = cash[:, :, 4], cash[:, :, 5]
    index_log = positive_log(index[:, :, 3])
    recent = position[:, :, 1]
    add("溢价指数", prem[ix], True, "现货")
    add("溢价六小时偏移", prem[ix] - history_sum(prem, 6, ix) / 6, True, "现货")
    add("合约与指数偏离", prior - index_log[ix], True, "现货")
    gap = prior - spot[ix]
    add("合约与现货偏离", gap, True, "现货")
    add("相对现货六小时", gap - shift(gap, 6), True, "现货")
    contract = shift(tape[:, :, :, 3:5].sum(axis=1), 2)
    for length in (1, 6, 24):
        amount = history_sum(total, length, ix)
        orders = trailing(contract.sum(2), length)
        imbalance = ratio(history_sum(2 * buy - total, length, ix), amount)
        futures = ratio(trailing(contract[:, :, 1] - contract[:, :, 0], length), orders)
        add(f"现货主动{length}", imbalance, True, "现货")
        add(f"期现主动差{length}", futures - imbalance, True, "现货")
        add(f"期现成交比{length}", positive_log(ratio(orders, amount)), False, "现货")
    steps = tape[:, :m]
    path = positive_log(steps[:, :, :, 0])
    before = positive_log(shift(tape[:, -1, :, 0], 1))
    diff = np.diff(np.concatenate([before[:, None], path], axis=1), axis=1)
    movement = path[:, -1] - before
    delta = steps[:, :, :, 4] - steps[:, :, :, 3]
    volume = steps[:, :, :, 4] + steps[:, :, :, 3]
    flow = ratio(delta.sum(1), volume.sum(1))
    highs = np.max(path, axis=1)
    lows = np.min(path, axis=1)
    add("三分钟涨跌", path[:, -1] - path[:, -4], True, "路径")
    add("后六与前六分钟", path[:, -1] - 2 * path[:, 5] + before, True, "路径")
    add("盘中区间位置", 2 * ratio(path[:, -1] - lows, highs - lows) - 1, True, "路径")
    add("趋势效率", ratio(movement, np.abs(diff).sum(1)), True, "路径")
    add("一分钟震荡", np.sqrt((diff**2).sum(1)), False, "路径")
    add("尾段成交集中度", ratio(volume[:, -3:].sum(1), volume.sum(1)), False, "路径")
    add(
        "主动方向改变",
        ratio(delta[:, 6:].sum(1), volume[:, 6:].sum(1)) - ratio(delta[:, :6].sum(1), volume[:, :6].sum(1)),
        True,
        "路径",
    )
    add("每分钟冲击", ratio(np.abs(diff).sum(1), np.log1p(np.maximum(0, volume.sum(1)))), False, "路径")
    add("双向成交金额下限", positive_log(np.min(steps[:, -3:, :, 3:5].sum(1), axis=2)), False, "路径")
    gap = path - positive_log(marks[:, :m, :, 3])
    add("短期标记差", np.median(gap[:, -3:], axis=1), True, "路径")
    add("标记差变化", np.median(gap[:, -3:], axis=1) - np.median(gap[:, :3], axis=1), True, "路径")
    add("方向与增仓", flow * recent, True, "路径")
    settled = np.where(np.isfinite(market[:, :, 2]), market[:, :, 2], np.nan)
    paid = ratio(shift(settled, 1), shift(market[:, :, 1], 1))
    add("上一日资金费", trailing(paid, 24), True, "路径")
    extra = np.stack(list(fields.values()), axis=-1).astype(np.float32)
    result = np.concatenate([x, extra], axis=3)
    require(not np.isinf(result[eligible]).any(), "市场特征出现无穷值")
    return result, eligible, safe, labels + list(fields), groups


def interval(stamps, offset):
    require(stamps.ndim == 1 and len(stamps) >= 48 and np.all(np.diff(stamps) == 3600), "小时资料时序错误")
    indices = np.flatnonzero((stamps + offset) % 86400 == 0)
    i = int(indices[0])
    j = i + (len(stamps) - i) // 24 * 24
    require(j > i, "无完整自然日")
    return slice(i, j)


def audit_grid(values, status, goal):
    require(values.shape == status.shape and values.shape[0] % 24 == 0, "完整交易日与动作数量不符")
    require(
        np.isin(status, [-2, -1, 0, 1, 2, 3]).all() and np.isfinite(values[status == 0]).all(),
        "单笔交易结果无效",
    )
    n = len(values) // 24
    amounts = np.where(status == 0, values, 0).reshape(n, -1)
    return np.maximum(amounts.max(1), 0.0), (amounts >= goal).sum(1)
