from __future__ import annotations

import numpy as np
from numba import njit

from .feedback import require
from .monthly_entry import ratio, shift, trailing


def relative(values, minimum):
    ready = np.isfinite(values)
    center = np.ma.median(np.ma.masked_invalid(values), axis=1).filled(np.nan)
    center[ready.sum(1) < minimum] = np.nan
    return values - center[:, None]


def reversal(tape, marks, listed, blocked, position, params):
    hours, _, width, _ = tape.shape
    require(
        tape.shape == (hours, 60, width, 5)
        and marks.shape == (hours, 60, width, 4)
        and position.shape[:2] == (hours, width)
        and listed.shape == blocked.shape == (hours, width),
        "行情维度不匹配",
    )
    length = params["回看"]
    period = params["趋势"]
    minute = params["确认"]
    require(0 < minute < 15 and 0 < period < length and hours >= length + 1, "回看或成交前时点不符")
    close = tape[:, -1, :, 0]
    last = shift(np.log(np.where(close > 0, close, np.nan)), 1)
    early = tape[:, minute - 1, :, 0]
    delta = np.log(np.where(early > 0, early, np.nan)) - last
    volume = tape[:, :minute, :, 3:5].sum(1)
    flow = ratio(volume[:, :, 1] - volume[:, :, 0], volume.sum(2))
    excess = relative(last - shift(last, 1), params["候选数"])
    sigma = np.sqrt(trailing(excess**2, length) * period / length)
    move = relative(last - shift(last, period), params["候选数"])
    z = ratio(move, sigma)
    source = marks[:, :, :, 0].copy()
    source[:, 1:] = marks[:, :-1, :, 3]
    source[1:, 0] = marks[:-1, -1, :, 3]
    adverse = np.stack(
        [
            np.max(ratio(marks[:, :, :, 1], source) - 1, axis=1),
            np.max(1 - ratio(marks[:, :, :, 2], source), axis=1),
        ],
        axis=2,
    )
    extreme = np.full_like(adverse, np.nan)
    extreme[length:] = np.lib.stride_tricks.sliding_window_view(adverse[:-1], length, axis=0).max(axis=-1)
    sell_ok = (extreme[:, :, 0] < params["跳变"]) & (blocked <= 0)
    buy_ok = extreme[:, :, 1] < params["跳变"]
    clear = listed & (abs(z) >= params["偏离"]) & np.isfinite(z) & (early > 0)
    choice = np.zeros((hours, len(params["方案"])), dtype=np.int64)
    for policy in range(choice.shape[1]):
        side = np.sign(z) if policy == 5 else -np.sign(z)
        available = clear.copy()
        if policy != 8:
            available &= np.where(side > 0, buy_ok, sell_ok)
        else:
            available &= (side > 0) | (blocked <= 0)
        if policy not in (4, 6):
            available &= side * delta > 0
        if policy not in (3, 6):
            available &= side * flow >= params["主动"]
        if policy in (0, 8):
            available &= position[:, :, 1] < 0
        if policy in (2, 5):
            available &= position[:, :, 1] > 0
        if policy == 7:
            available &= side * position[:, :, 3] > 0
        weights = np.where(available, abs(z), 0)
        take = np.flatnonzero(weights.max(1) > 0)
        column = weights.argmax(1)[take]
        choice[take, policy] = (column + 1) * side[take, column].astype(int)
    require(not choice[: length + 1].any(), "未满足历史期的信号")
    return choice, z, delta, flow


@njit(cache=True)
def reserve_hours(clock, ranges, intents, offset, hold):
    n = len(clock)
    selected = np.zeros((n, 2), dtype=np.int64)
    permitted = np.zeros(n, dtype=np.bool_)
    for left, right in ranges:
        h = left
        while h < right:
            if not intents[h]:
                h += 1
                continue
            hours_left = 24 - (clock[h] + offset) // 3600 % 24
            until = min(h + hours_left, h + hold, right)
            selected[h:until, 0] = intents[h]
            permitted[h] = True
            h = min(h + hold + 1, h + hours_left, right)
    return selected, permitted


def splice(primary, original, proposal, available, paused, standalone):
    require(
        primary.shape == proposal.shape
        and original.shape == available.shape
        and len(primary) == len(original) == len(paused),
        "两组订单长度不同",
    )
    if standalone:
        return proposal, available
    merged = np.where(paused[:, None], proposal, primary)
    permit = np.where(paused[:, None], available, original)
    require(np.array_equal(merged[~paused], primary[~paused]), "非暂停日被改动")
    return merged, permit
