from __future__ import annotations

import numpy as np

from .feedback import require


def available_history(clock, tape, marks, blocked, interest, spec):
    n, minutes, width, _ = tape.shape
    stop = spec["初判"]
    length = spec["前期"] + spec["近期"]
    early = spec["风险小时"]
    require(
        minutes == 60
        and n > early
        and np.all(np.diff(clock) == 3600)
        and n == len(clock)
        and 0 < stop < 15
        and stop < length <= 60
        and 0 < spec["近期"] < stop
        and marks.shape == (n, 60, width, 4)
        and interest.shape == blocked.shape == (n, width),
        "分钟确认资料范围有误",
    )
    time = np.arange(early, n)
    selected = time * 60 + stop
    sample = selected[:, None] + np.arange(-length, 0)
    prices = tape.reshape(n * 60, width, 5)[sample, :]
    reference = marks.reshape(n * 60, width, 4)[sample, :, 3]
    observed = prices[:, :, :, 0]
    good = (reference > 0) & (observed > 0) & np.isfinite(reference) & np.isfinite(observed)
    raw = np.log(np.divide(observed, reference, out=np.full_like(observed, np.nan, dtype=float), where=good))
    now = spec["近期"]
    earlier = np.median(raw[:, :-now], axis=1)
    latest = np.median(raw[:, -now:], axis=1)
    volume = prices[:, -now:, :, 3:].sum(axis=1, dtype=float)
    sell, buy = volume[:, :, 0], volume[:, :, 1]
    liquid = (sell > 0) & (buy > 0) & np.isfinite(sell + buy)
    active = np.divide(buy - sell, buy + sell, out=np.zeros_like(buy), where=liquid)
    base = marks[:, :, :, 0].copy()
    base[:, 1:] = marks[:, :-1, :, 3]
    base[1:, 0] = marks[:-1, -1, :, 3]
    valid = (base > 0) & np.isfinite(base)
    high = np.divide(marks[:, :, :, 1], base, out=np.full_like(base, np.nan, dtype=float), where=valid) - 1
    low = 1 - np.divide(marks[:, :, :, 2], base, out=np.full_like(base, np.nan, dtype=float), where=valid)

    def clear(values):
        peaks = np.max(values, axis=1)
        previous = np.lib.stride_tricks.sliding_window_view(peaks[:-1], early, axis=0).max(-1)
        return np.isfinite(previous) & (previous < spec["跳幅"])

    short = clear(high) & (blocked[time] <= 0)
    long = clear(low)
    return time, earlier, latest, active, liquid, short, long, interest[time]


def price_dislocation(clock, tape, marks, blocked, interest, names, spec):
    n = len(clock)
    require(names.shape == blocked.shape and (names == names[:1]).all(), "换月后须重新观察实际名单")
    t, old, new, flow, volume, short, long, oi = available_history(
        clock, tape, marks, blocked, interest, spec
    )
    hour = (clock[t] + spec["偏移"]) // 3600 % 24
    signals = np.zeros((2, len(spec["信号"]), n), dtype=np.int64)
    for mode, length in enumerate(spec["期限"]):
        if not length:
            continue
        limit = {7: 15, 8: 50}.get(mode, spec["基点"]) / 1e4
        side = np.sign(old) if mode == 3 else -np.sign(old)
        allow = (
            (abs(old) >= limit)
            & (abs(new) >= limit * spec["保留比"])
            & (old * new > 0)
            & volume
            & ((hour + length < 24)[:, None])
        )
        allow &= abs(new) >= abs(old) if mode == 2 else abs(new) < abs(old)
        allow &= np.where(side > 0, long, short)
        if mode == 4:
            allow &= flow * side > 0
        if mode == 5:
            allow &= oi > 0
        if mode == 6:
            allow &= oi < 0
        for b in (0, 1):
            valid = allow if not b else allow & (names[t] != spec["排除"])
            index = np.flatnonzero(valid.any(1))
            picked = np.argmax(np.where(valid[index], abs(old[index]), -np.inf), axis=1)
            signals[b, mode, t[index]] = side[index, picked].astype(int) * (picked + 1)
    return signals, t, old, new, flow, oi


def admission(active, standalone, rows):
    require(len(rows) == len(active) > 0 and rows.ndim == 2 and active.dtype == np.bool_, "准入日历不符")
    result = rows.copy()
    result[~active, 0] = 0
    result[:-1, 0][~active[1:]] = 0
    if standalone:
        result[:, 0] = 0
    return result, np.ones(len(active), dtype=bool)
