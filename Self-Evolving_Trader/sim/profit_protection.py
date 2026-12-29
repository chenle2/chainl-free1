from __future__ import annotations

import math

import numpy as np
from numba import njit

from .feedback import require
from .leveraged_day import quote


def split_positions(fills):
    active = {}
    result = []
    for i, record in enumerate(fills):
        column = int(record[1])
        if not record[6]:
            require(column not in active, "同一标的重复开仓")
            active[column] = [i, []]
            continue
        require(column in active, "平仓没有原始持仓")
        a, orders = active[column]
        orders.append(i)
        qty = fills[a, 2]
        close = math.fsum(float(fills[k, 2]) for k in orders)
        require(abs(close) <= abs(qty) + 1e-7, "平仓量超过原仓位")
        if abs(qty + close) <= max(1e-10, abs(qty) * 1e-13):
            result.append((fills[a], fills[orders]))
            del active[column]
    require(not active, "账户仍有未核对持仓")
    return result


@njit(cache=True)
def protection(entry, exits, clock, market, tape, mark, step, cfg, config):
    arm, minimum, method, target = config
    initial = int(entry[0])
    j = int(entry[1])
    side = 1 if entry[2] > 0 else -1
    amount = abs(entry[2])
    basis = entry[3]
    remaining = amount
    fee = entry[4]
    paid = 0.0
    gross = 0.0
    limit = math.floor(amount * target / step + 1e-8) * step
    reduced = 0.0
    peak = -np.inf
    ready = -1
    trigger = -1
    action = -1
    scheduled = -1
    stop_seen = False
    k = 0
    finish = int(exits[-1, 0])
    actual_end = finish
    for stamp in range(initial, finish + 60, 60):
        h = (stamp - clock[0]) // 3600
        minute = stamp // 60 % 60
        tick = market[h, j, 4]
        if minute == 0 and stamp > initial:
            paid += side * remaining * market[h, j, 2]
        planned = False
        while k < len(exits) and int(exits[k, 0]) == stamp:
            planned = True
            sub = min(remaining, abs(exits[k, 2]))
            gross += side * sub * (exits[k, 3] - basis)
            fee += sub * exits[k, 3] * cfg[10]
            remaining -= sub
            k += 1
        if not planned and scheduled >= 0 and stamp >= scheduled and not stop_seen and reduced < limit:
            price, volume = quote(tape[h, minute, j], -side, tick, cfg[11])
            available = math.floor(volume * cfg[12] / step + 1e-9) * step
            sub = min(remaining, available, limit - reduced)
            if 0 < price < np.inf and sub >= step * 1e-5:
                gross += side * sub * (price - basis)
                fee += sub * price * cfg[10]
                remaining -= sub
                reduced += sub
                if action < 0:
                    action = stamp
        if remaining < step * 1e-7:
            actual_end = stamp
            break
        reference = mark[h, minute, j, 3]
        adverse = mark[h, minute, j, 2] if side > 0 else mark[h, minute, j, 1]
        stop = basis * (1 - cfg[6] * side)
        stop = math.ceil(stop / tick - 1e-9) * tick if side > 0 else math.floor(stop / tick + 1e-9) * tick
        if (adverse - stop) * side <= 0:
            stop_seen = True
        current = side * (reference / basis - 1)
        peak = max(peak, current)
        if method == 0 or stop_seen:
            continue
        if ready < 0 and peak >= arm:
            ready = stamp
        threshold = minimum if method == 1 else peak * minimum
        if ready >= 0 and trigger < 0 and current <= threshold:
            trigger = stamp
            scheduled = stamp + int(cfg[9]) * 60
    assert abs(remaining) < step * 1e-6 and actual_end <= finish
    assert action < 0 or ready <= trigger < action
    return np.array(
        [gross - fee - paid, gross, fee, paid, ready, trigger, scheduled, action, reduced, actual_end]
    )
