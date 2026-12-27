from __future__ import annotations

import math
import numpy as np
from numba import njit


@njit(cache=True)
def match_volume(
    initial, requested, step, minimum, min_notional, budget, per_asset, fraction, opening, quantity, value
):
    m, window = opening.shape
    if not 0 < budget < np.inf or not 0 < per_asset <= 1 or not 0 < fraction <= 1:
        raise ValueError("成交资金或参与率无效")
    if m == 0 or not 1 <= window <= 60 or quantity.shape != (m, window, 2) or value.shape != (m, window, 2):
        raise ValueError("分钟成交维度无效")
    if (
        initial.size != m
        or requested.size != m
        or step.size != m
        or minimum.size != m
        or min_notional.size != m
    ):
        raise ValueError("组合数量与交易约束数量不一致")
    held = np.empty(m, np.int64)
    due = np.empty(m, np.int64)
    delta = np.zeros((m, window), np.int64)
    gross = np.zeros(m)
    cutoff = np.full(m, -1, np.int64)
    wishes = np.zeros(m)
    constrained = np.zeros(m, np.bool_)
    for j in range(m):
        if not (
            0 < step[j] < np.inf
            and 0 < minimum[j] < np.inf
            and 0 <= min_notional[j] < np.inf
            and math.isfinite(initial[j])
            and math.isfinite(requested[j])
        ):
            raise ValueError("交易精度或持仓量无效")
        held[j] = round(initial[j] / step[j])
        due[j] = round(requested[j] / step[j])
        if abs(held[j] - initial[j] / step[j]) > 1e-5 or abs(due[j] - requested[j] / step[j]) > 1e-5:
            raise ValueError("持仓数量不符合约定精度")
    for k in range(window):
        total = 0.0
        required = 0.0
        active = False
        for j in range(m):
            if held[j] == due[j] and held[j] == 0:
                wishes[j] = 0.0
                continue
            px = opening[j, k]
            if not 0 < px < np.inf:
                raise ValueError("缺少调仓时点参考价")
            used = abs(held[j]) * step[j] * px
            total += used
            active |= held[j] != due[j]
            if (held[j] < 0 < due[j] or due[j] < 0 < held[j]) or abs(due[j]) <= abs(held[j]):
                wishes[j] = 0.0
                continue
            nominal = (abs(due[j]) - abs(held[j])) * step[j] * px
            wishes[j] = min(nominal, max(0.0, per_asset * budget - used))
            required += wishes[j]
        if not active:
            break
        share = min(1.0, max(0.0, budget - total) / max(1.0e-12, required))
        for j in range(m):
            if due[j] == held[j]:
                continue
            px = opening[j, k]
            change = due[j] - held[j]
            buy = change > 0
            increase = (buy and held[j] >= 0) or (not buy and held[j] <= 0)
            if increase:
                room = math.floor(share * wishes[j] / px / step[j] + 1e-8)
                if room < abs(change):
                    constrained[j] = True
                proposal = min(abs(change), room)
                if proposal * step[j] * px < min_notional[j]:
                    continue
            else:
                proposal = min(abs(change), abs(held[j]))
            if proposal * step[j] + step[j] * 1.0e-7 < minimum[j]:
                continue
            label = int(buy)
            size = quantity[j, k, label]
            turnover = value[j, k, label]
            if not (0 <= size < np.inf and 0 <= turnover < np.inf) or (size > 0 and turnover <= 0):
                raise ValueError("分钟可成交量或成交额无效")
            if size == 0:
                continue
            possible = math.floor(size * fraction / step[j] + 1.0e-9)
            fill = min(possible, proposal)
            if fill <= 0:
                continue
            signed = fill if buy else -fill
            held[j] += signed
            delta[j, k] = signed
            gross[j] += fill * step[j] * turnover / size
            cutoff[j] = k
    final = held * step
    avg = np.zeros(m)
    for j in range(m):
        actual = abs(delta[j].sum()) * step[j]
        if actual > 0:
            avg[j] = gross[j] / actual
    return final, avg, cutoff, delta, constrained
