from __future__ import annotations

import numpy as np

from .feedback import require
from .monthly_entry import ratio, shift, trailing


def directional_inputs(clock, tape, marks, market, signals, blocked, minute, offset, shock):
    n, width = signals.shape
    require(
        len(clock) == n
        and tape.shape == (n, 60, width, 5)
        and marks.shape == (n, 60, width, 4)
        and market.shape[:2] == blocked.shape == signals.shape
        and 0 < minute < 15
        and 0 < shock < 1,
        "入场信息形状异常",
    )
    side = np.broadcast_to(np.array([-1.0, 1.0]), (n, width, 2))
    slots = {}

    def add(key, value, signed):
        data = np.broadcast_to(np.asarray(value)[..., None], side.shape)
        slots[key] = data * side if signed else data

    slots["方向"] = side
    add("相对信号", signals, True)
    add("信号强度", abs(signals), False)
    hour = (clock + offset) // 3600 % 24
    add("日内正弦", np.sin(hour[:, None] * np.pi / 12), False)
    add("日内余弦", np.cos(hour[:, None] * np.pi / 12), False)
    short = len(slots)
    price = tape[:, :, :, 0]
    last = shift(price[:, -1], 1)
    prior = np.log(np.where(last > 0, last, np.nan))
    early = price[:, minute - 1]
    movement = np.log(np.where(early > 0, early, np.nan)) - prior
    changes = prior - shift(prior, 1)
    values = shift(tape[:, :, :, 3:5].sum(axis=1), 1)
    flow = values[:, :, 1] - values[:, :, 0]
    gross = values.sum(2)
    opening = tape[:, :minute, :, 3:5].sum(axis=1)
    first = opening.sum(2)
    add("盘初变动", movement, True)
    add("盘初波幅", abs(movement), False)
    add("盘初买卖", ratio(opening[:, :, 1] - opening[:, :, 0], first), True)
    add("盘初放量", ratio(first, trailing(gross, 6) * (minute / 360)), False)
    add("价位比例", ratio(market[:, :, 4], early), False)
    add("成交额", np.log1p(np.maximum(gross, 0)), False)
    for length in (1, 6, 24):
        delta = prior - shift(prior, length)
        center = np.ma.median(np.ma.masked_invalid(delta), axis=1).filled(np.nan)[:, None]
        add(f"{length}小时价格", delta, True)
        add(f"{length}小时相对变动", delta - center, True)
        add(f"{length}小时市场", center, True)
        add(f"{length}小时主动流", ratio(trailing(flow, length), trailing(gross, length)), True)
        add(f"{length}小时波动", np.sqrt(trailing(changes**2, length) / length), False)
    before = marks[:, :, :, 0].copy()
    before[:, 1:] = marks[:, :-1, :, 3]
    before[1:, 0] = marks[:-1, -1, :, 3]
    adverse_up = np.max(ratio(marks[:, :, :, 1], before) - 1, axis=1)
    adverse_down = np.max(1 - ratio(marks[:, :, :, 2], before), axis=1)
    jumps = np.stack([adverse_up, adverse_down], axis=-1)
    high = np.full_like(jumps, np.nan)
    if n > 24:
        high[24:] = np.lib.stride_tricks.sliding_window_view(jumps[:-1], 24, axis=0).max(axis=-1)
    slots["过去一天不利跳变"] = high
    x = np.stack(list(slots.values()), axis=-1).astype(np.float32)
    valid = (
        (np.arange(n)[:, None] >= 25)
        & (early > 0)
        & (market[:, :, 5] > 0)
        & (market[:, :, 4] > 0)
        & np.isfinite(signals)
        & np.isfinite(trailing(changes, 24))
    )
    allowed = valid[:, :, None] & ((side > 0) | (blocked[:, :, None] <= 0))
    require(not np.isinf(x[allowed]).any(), "输入出现无穷值")
    return x, allowed, allowed & (high < shock), list(slots), short


def execution_target(values, status, penalty):
    require(status.shape == values.shape and len(status) == 2 and penalty > 0, "执行场景不一致")
    require(
        np.isin(status, [-2, -1, 0, 1, 2, 3]).all() and np.array_equal(status[0] == -2, status[1] == -2),
        "可用动作变化",
    )
    require(np.isfinite(values[status == 0]).all(), "结果缺失")
    cash = np.where(status > 0, -penalty, np.where(status == 0, values, 0.0))
    return np.where(status[0] == -2, np.nan, cash.mean(axis=0))


def time_cohort(clock, start, training, gap, stride, phase, offset):
    require(
        training > 0
        and gap >= 1
        and (start + offset) % 86400 == 0
        and 0 <= phase < stride
        and 24 % stride == 0,
        "训练期设置错误",
    )
    past = start - gap * 86400
    slots = np.flatnonzero(
        (clock >= past - training * 86400) & (clock < past) & (((clock + offset) // 3600) % stride == phase)
    )
    require(
        len(slots) == training * 24 // stride and np.all(np.diff(clock[slots]) == stride * 3600),
        "实测训练期不连续",
    )
    require(clock[slots[-1]] + stride * 3600 <= past, "结果尚未到期")
    return slots


def supervised(x, target, mask, ids, features):
    present = mask[ids]
    t, j, side = np.nonzero(present)
    values = target[ids[t], j, side]
    require(len(values) > 0 and np.isfinite(values).all(), "历史目标缺失")
    counts = np.bincount(t)
    weights = 1 / counts[t]
    weights /= weights.mean()
    return x[ids[t], j, side, :features], values, weights
