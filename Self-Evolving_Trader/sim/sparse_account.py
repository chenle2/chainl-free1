from __future__ import annotations

import numpy as np
from numba import njit

from .feedback import require
from .partial_account import staged


def empty_days(targets, include, policy):
    require(
        targets.shape == (len(include) * 24, 2) and include.dtype == np.bool_ and 0 <= policy <= 3,
        "日内计划错位",
    )
    plans = targets.reshape(len(include), 24, 2)
    no_orders = ~np.any(plans != 0, axis=(1, 2))
    last_hour = np.any(plans[:, -1] != 0, axis=1)
    possible = np.zeros(len(include), dtype=bool)
    if policy:
        possible[1:] = last_hour[:-1] & include[:-1] & include[1:]
    return (~include) | (no_orders & ~possible)


@njit(cache=True)
def idle(clock, begin, end, state, origin, ledger, offset):
    assert abs(state[0] - state[5]) < 1e-8 and state[0] > 0
    cash = state[0]
    current = begin
    while current < end:
        local = (clock[current] + offset) // 86400 - origin
        hour = (clock[current] + offset) // 3600 % 24
        if hour == 0:
            state[1] = cash
            state[2] = 0.0
            state[6] = cash
            ledger[local, 0] = cash
            ledger[local, 17] = cash
        following = current + 24 - hour
        if following <= end:
            ledger[local, 1] = cash
            ledger[local, 18] = cash
        current = following


@njit(cache=True)
def sparse(
    clock,
    ranges,
    lots,
    market,
    tape,
    mark,
    selected,
    allows,
    params,
    begin,
    end,
    state,
    origin,
    days,
    include,
    policy,
    audit,
    grace,
    kind,
    skipped,
):
    h = begin
    offset = int(params[14])
    assert len(skipped) == len(include)
    assert len(days) == len(skipped)
    while h < end:
        index = (clock[h] + offset) // 86400 - origin
        first = h
        skip = skipped[index]
        while h < end:
            local = (clock[h] + offset) // 86400 - origin
            if skipped[local] != skip:
                break
            remaining = 24 - (clock[h] + offset) // 3600 % 24
            h = min(end, h + remaining)
        if skip:
            idle(clock, first, h, state, origin, days, offset)
            continue
        flag, at, minute = staged(
            clock,
            ranges,
            lots,
            market,
            tape,
            mark,
            selected,
            allows,
            params,
            first,
            h,
            state,
            origin,
            days,
            include,
            policy,
            audit,
            grace,
            kind,
        )
        if flag:
            return flag, at, minute
    return 0, -1, -1
