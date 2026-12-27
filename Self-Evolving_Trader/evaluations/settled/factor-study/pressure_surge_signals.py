from __future__ import annotations
import numpy as np


def relative(mark, n):
    shape = mark.shape
    base = mark[:-n]
    last = mark[n:]
    active = (base > 0.0) & np.isfinite(base) & (last > 0.0) & np.isfinite(last)
    enough = active.sum(1) >= 16
    change = np.divide(last, base, out=np.ones_like(last), where=active) - 1.0
    effect = np.zeros(shape)
    peer = np.zeros(len(mark))
    peer[n:][enough] = np.nanmedian(np.where(active[enough], change[enough], np.nan), axis=1)
    effect[n:][enough] = change[enough]
    return effect, effect - peer[:, None]


def summarize(mark, volume, downdraft):
    fast, pace = relative(mark, 15)
    slow, trend = relative(mark, 60)
    high = (fast >= 0.10) & (pace >= 0.08)
    rising = (slow >= 0.15) & (trend >= 0.10)
    t, j = np.nonzero(rising | (fast >= 0.10))
    lots = []
    data = []
    for when, index in zip(t, j, strict=True):
        demand = volume[when - 2 : when + 1, index]
        previous = volume[when - 62 : when - 2, index].sum() if when >= 62 else 0.0
        turnover = demand.sum()
        buy = demand[:, 1].sum() / turnover if turnover > 0 else -1.0
        factor = 20.0 * turnover / previous if previous > 0.0 else -1.0
        bear = bool(downdraft[max(0, when - 59) : when + 1, :2].any())
        signal = bool(high[when, index])
        other = bool(rising[when, index])
        big = fast[when, index] >= 0.20
        strong = slow[when, index] >= 0.30
        flags = [
            signal,
            signal,
            signal,
            other,
            other or signal,
            signal and buy >= 0.60,
            signal and factor >= 3.0,
            signal and not bear,
            fast[when, index] >= 0.10,
        ]
        for variant, apply in enumerate(flags):
            if not apply:
                continue
            all_now = big
            if variant == 3:
                all_now = strong
            elif variant == 4:
                all_now = (signal and big) or (other and strong)
            elif variant == 2:
                all_now = True
            decision = 0 if variant == 1 else 6 if all_now else 3
            lots.append([variant, when, index, decision])
        data.append(
            [
                when,
                index,
                fast[when, index],
                pace[when, index],
                slow[when, index],
                trend[when, index],
                buy,
                factor,
                int(bear),
            ]
        )
    return lots, data
