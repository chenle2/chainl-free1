from __future__ import annotations

import numpy as np
from numba import njit

from .feedback import require
from .leveraged_day import capacity, simulate
from .realized_days import streak


@njit(cache=True)
def loss_fraction(opening, initial, fraction, ratio, cap, mode):
    if mode == 0:
        return ratio
    available = capacity(opening, initial, fraction)
    loss = ratio * available
    if mode == 2:
        loss = min(loss, cap)
    return loss / opening


@njit(cache=True)
def run_section(
    clock,
    ranges,
    lots,
    market,
    tape,
    marks,
    signal,
    permits,
    params,
    start,
    end,
    state,
    first_day,
    ledger,
    rule,
    limit,
):
    cfg = params.copy()
    hour = start
    while hour < end:
        local = (clock[hour] + int(params[14])) // 3600 % 24
        budget = state[0] if local == 0 else state[1]
        assert budget > 0 and 0 <= rule <= 2
        cfg[7] = loss_fraction(budget, params[0], params[3], params[7], limit, rule)
        stop = min(end, hour + 24 - local)
        status, h, m = simulate(
            clock,
            ranges,
            lots,
            market,
            tape,
            marks,
            signal,
            permits,
            cfg,
            hour,
            stop,
            state,
            first_day,
            ledger,
        )
        if status:
            return status, h, m
        hour = stop
    return 0, -1, -1


def score_days(stamp, ledger, state, initial, status, fail, goal, months):
    done = ledger[:, 1] > 0
    require(not ((~done[:-1]) & done[1:]).any() and (status != 0 or done.all()), "账户中途缺少结算")
    count = int(done.sum())
    earned = ledger[:count, 13]
    full = status == 0 and count == len(ledger)
    if count:
        require(
            abs(ledger[0, 0] - initial) < 1e-7 and abs(ledger[count - 1, 1] - initial - earned.sum()) < 1e-6,
            "账户期末金额不一致",
        )
        require(
            np.allclose(ledger[:count, 0] + earned, ledger[:count, 1], rtol=0, atol=1e-6), "当日结算未核对"
        )
        require(
            np.allclose(ledger[1:count, 0], ledger[: count - 1, 1], rtol=0, atol=1e-6), "续接本金出现差额"
        )
    if full:
        require(abs(state[0] - initial - earned.sum()) < 1e-6, "完整账户合计不符")
    mask = earned >= goal
    run, first = streak(mask)
    empty, empty_start = streak(ledger[:count, 5] == 0)
    passed = 0
    opportunities = 0
    if full:
        for a, b in months:
            if a < 0 or b > count:
                continue
            opportunities += 1
            if mask[a:b].all():
                passed += 1
    peak_loss = float(state[4]) * 100 if full else None
    total = float(earned.sum())
    return [
        int(stamp),
        len(ledger),
        count,
        status,
        fail if status else None,
        total,
        initial + total,
        total if full else None,
        total / (len(ledger) * 24) if full else None,
        peak_loss,
        float(earned.min()) if count else None,
        float(earned.max()) if count else None,
        float(ledger[:count, 1].min()) if count else None,
        float(ledger[:count, 1].max()) if count else None,
        int(mask.sum()),
        run,
        int(stamp + first * 86400) if run else None,
        int(full and run >= 30),
        passed,
        opportunities,
        int((earned > 0).sum()),
        int((ledger[:count, 5] == 0).sum()),
        empty,
        int(stamp + empty_start * 86400) if empty else None,
        int((ledger[:count, 12] < 0).sum()),
        int(ledger[:count, 5].sum()),
        float(ledger[:count, 3].sum()),
        float(ledger[:count, 4].sum()),
        int((ledger[:count, 15] > 0).sum()),
        int((ledger[:count, 16] > 0).sum()),
        float(ledger[:count, 10].max()) if count else None,
        float(ledger[:count, 9].max()) if count else None,
    ]
