from __future__ import annotations

import math

import numpy as np
from numba import njit

from .leveraged_day import coverage, quote


@njit(cache=True)
def proposed(tape, marks, market, lot, h, slot, side, minute, cap, cfg):
    leverage, maintenance, stop = cfg[1], cfg[4], cfg[6]
    fee, slippage, part, drift = cfg[10:14]
    tick = market[h, slot, 4]
    step = lot[0, slot]
    reference = tape[h, minute - 1, slot, 0]
    if not 0 < reference < np.inf or not 0 < step < np.inf or not 0 < tick < np.inf:
        return 0.0, 0.0
    quantity = math.floor(cap / (reference * (1 + drift) * step) + 1e-9) * step
    lower = math.ceil(reference * (1 - drift) / tick - 1e-10) * tick
    upper = math.floor(reference * (1 + drift) / tick + 1e-10) * tick
    price, volume = quote(tape[h, minute, slot], side, tick, slippage)
    if not 0 < price < np.inf or (price > upper if side > 0 else price < lower):
        return 0.0, 0.0
    filled = min(quantity, math.floor(volume * part / step + 1e-9) * step)
    if (
        filled < lot[1, slot]
        or filled * min(price, reference) < lot[2, slot] * 1.0002
        or filled <= 0
        or filled * price > cap + 1e-6
    ):
        return 0.0, 0.0
    raw = price * (1 - stop * side)
    trigger = (math.ceil(raw / tick - 1e-9) if side > 0 else math.floor(raw / tick + 1e-9)) * tick
    prior = marks[h, minute - 1, slot, 3]
    if not 0 < prior < np.inf or (prior - trigger) * side <= 0 or (price - trigger) * side <= 0:
        return 0.0, 0.0
    if (
        coverage(
            price, side * filled, trigger, filled * price * fee, leverage, maintenance, tick, fee, slippage
        )
        <= 0
    ):
        return 0.0, 0.0
    return filled, price


@njit(cache=True)
def simultaneous(clock, ranges, lots, market, tape, marks, selected, allowed, cfg, lag):
    count = 0
    month = 0
    report = np.zeros((len(clock) * 2, 10))
    base = int(cfg[8])
    assert 0 < base <= base + lag < 50
    for hour in range(len(clock)):
        while hour >= ranges[month, 1]:
            month += 1
        chosen = 0
        for value in selected[hour]:
            if value and allowed[hour, abs(value) - 1] > 0:
                chosen += 1
        if not chosen:
            continue
        share = cfg[0] * cfg[2] / chosen
        for value in selected[hour]:
            slot = abs(value) - 1
            if not value or not allowed[hour, slot] > 0:
                continue
            side = 1 if value > 0 else -1
            x, p = proposed(tape, marks, market, lots[month], hour, slot, side, base, share, cfg)
            y, q = proposed(tape, marks, market, lots[month], hour, slot, side, base + lag, share, cfg)
            matched = min(x, y)
            a = min(p, tape[hour, base - 1, slot, 0])
            b = min(q, tape[hour, base + lag - 1, slot, 0])
            if matched * min(a, b) < lots[month, 2, slot] * 1.0002:
                matched = 0.0
            gross = side * (p - q) * matched
            price_gain = gross + (p - q) * matched * cfg[10]
            report[count] = np.array([float(clock[hour]), hour, slot, side, x, p, y, q, matched, price_gain])
            count += 1
    return report[:count]
