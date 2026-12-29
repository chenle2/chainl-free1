from __future__ import annotations

import numpy as np

from .feedback import require


def known_totals(net, span, embargo, shift):
    require(
        span > 0 and embargo >= 1 and shift >= 0 and net.ndim == 2 and net.shape[1] == 2, "滚动历史不完整"
    )
    result = np.full(net.shape, np.nan)
    begin = span + embargo + shift
    if begin >= len(net):
        return result
    bounds = np.arange(begin, len(net)) - embargo - shift
    sums = np.vstack([np.zeros((1, 2)), np.where(np.isfinite(net), net, 0).cumsum(axis=0)])
    missing = np.vstack([np.zeros((1, 2)), (~np.isfinite(net)).cumsum(axis=0)])
    observed = sums[bounds] - sums[bounds - span]
    good = (missing[bounds] - missing[bounds - span]) == 0
    result[begin:] = np.where(good, observed, np.nan)
    return result


def paused_days(net, periods, embargo, shift):
    a, b = [known_totals(net, n, embargo, shift) for n in periods]
    good = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    al, ah = a.T
    bl, bh = b.T
    both = (al <= 0) & (ah <= 0) & (bl <= 0) & (bh <= 0)
    every = (al > 0) & (ah > 0) & (bl > 0) & (bh > 0)
    plan = np.stack(
        [
            np.zeros_like(good),
            both,
            ah <= 0,
            bh <= 0,
            ~every,
            every,
            (ah <= 0) & (bh <= 0),
            (al <= 0) & (bl <= 0),
            (al <= 0) & (ah <= 0),
            (bl <= 0) & (bh <= 0),
        ],
        axis=0,
    )
    return plan & good[None, :], np.column_stack([a, b])


def restrict_hours(clock, starts, decisions, offset, permission):
    require(
        len(starts) == len(decisions)
        and np.all(np.diff(starts) == 86400)
        and np.all((starts + offset) % 86400 == 0),
        "自然日决策错位",
    )
    require(clock.shape == (len(permission),) and decisions.dtype == np.bool_, "准入时序错误")
    locations = np.floor_divide(clock - starts[0], 86400)
    included = (locations >= 0) & (locations < len(starts))
    blocked = np.zeros(len(clock), dtype=np.bool_)
    blocked[included] = decisions[locations[included]]
    updated = permission.copy()
    updated[blocked] = 0
    updated.setflags(write=False)
    return updated


def impact(reference, closed):
    require(reference.shape == closed.shape, "评价长度不符")
    good = np.isfinite(reference)
    cash = reference[closed & good]
    return [
        int(closed.sum()),
        int((closed & ~good).sum()),
        int((cash > 0).sum()),
        int((cash < 0).sum()),
        float(cash[cash > 0].sum()),
        float(-cash[cash < 0].sum()),
        float(-cash.sum()),
    ]
