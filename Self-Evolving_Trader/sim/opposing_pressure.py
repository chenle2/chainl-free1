from __future__ import annotations

import numpy as np
from numba import njit

from .feedback import require


def decision_values(tape, interest, ranges, minute):
    hours, _, assets, _ = tape.shape
    require(
        0 < minute < 15 and tape.shape == (hours, 60, assets, 5) and interest.shape == (hours, assets),
        "入场前资料维度错误",
    )
    require(
        len(ranges)
        and ranges[0, 0] == 0
        and ranges[-1, 1] == hours
        and np.array_equal(ranges[1:, 0], ranges[:-1, 1])
        and (ranges[:, 1] > ranges[:, 0]).all(),
        "合约时段不连续",
    )
    out = np.full((hours, assets, 3), np.nan)
    current = tape[:, minute - 1, :, 0]
    for a, b in ranges:
        a, b = int(a), int(b)
        before = current[a : b - 1]
        after = current[a + 1 : b]
        result = out[a + 1 : b]
        turnover = tape[a : b - 1, minute:, :, 3:5].sum(1, dtype=float) + tape[
            a + 1 : b, :minute, :, 3:5
        ].sum(1, dtype=float)
        total = turnover.sum(2)
        usable = (before > 0) & (after > 0) & np.isfinite(before) & np.isfinite(after)
        np.log(
            np.divide(after, before, out=np.full_like(before, np.nan, dtype=float), where=usable),
            out=result[:, :, 0],
        )
        np.divide(
            turnover[:, :, 1] - turnover[:, :, 0],
            total,
            out=result[:, :, 1],
            where=(total > 0) & np.isfinite(total) & (turnover >= 0).all(2),
        )
        result[:, :, 2] = interest[a + 1 : b]
    return out


@njit(cache=True)
def conflict(change, flow, interest, price_limit, flow_limit, mode):
    falling = change <= -price_limit
    opposed = flow <= -flow_limit
    rising = interest > 0
    if mode == 3:
        return falling and opposed
    if mode == 4:
        return falling and rising
    if mode == 5:
        return opposed and rising
    if mode == 6:
        return falling and opposed and interest < 0
    if mode == 7:
        return falling
    if mode == 8:
        return change >= price_limit and flow >= flow_limit and rising
    return falling and opposed and rising


@njit(cache=True)
def remove_conflicts(signals, allowed, values, ranges, price_limit, flow_limit, mode):
    assert (
        0 <= mode <= 12 and signals.shape[1] == 2 and signals.shape[0] == allowed.shape[0] == values.shape[0]
    )
    assert values.shape[1] == allowed.shape[1] and values.shape[2] == 3 and price_limit > 0 and flow_limit > 0
    target = signals.copy()
    permit = allowed.copy()
    events = np.zeros((len(signals), 2), dtype=np.int8)
    if not mode:
        return target, permit, events
    for first, end in ranges:
        previous = np.zeros(2, dtype=np.int8)
        for h in range(first + 1, end):
            for slot in range(2):
                v = signals[h, slot]
                if v == 0:
                    continue
                j = abs(v) - 1
                assert j < allowed.shape[1]
                side = 1 if v > 0 else -1
                parent = 0 if signals[h - 1, 0] == v else 1 if signals[h - 1, 1] == v else -1
                if parent < 0 and mode != 10:
                    continue
                inherited = previous[parent] if parent >= 0 and mode != 9 else 0
                if inherited:
                    code = 2
                elif conflict(
                    values[h, j, 0] * side,
                    values[h, j, 1] * side,
                    values[h, j, 2],
                    price_limit,
                    flow_limit,
                    mode,
                ):
                    code = 3 if mode == 12 else 1
                else:
                    code = 0
                events[h, slot] = code
                if code == 0 or code == 3:
                    continue
                if mode == 2:
                    permit[h, j] = 0
                elif mode == 11:
                    target[h, 0] = 0
                    target[h, 1] = 0
                else:
                    target[h, slot] = 0
            previous[:] = events[h]
    return target, permit, events
