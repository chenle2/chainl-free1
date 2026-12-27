from __future__ import annotations
from numba import njit
import numpy as np
import math

COSTS = ["市场方向", "合约相对走势", "成交时点", "滑点", "手续费", "资金费", "到期处理"]
HEAD = COSTS + [
    "最大负项",
    "首笔索引",
    "最近加仓索引",
    "退出小时索引",
    "月内序号",
    "整点观测最大浮盈率",
    "整点观测最大浮亏率",
    "平仓次数",
    "加仓次数",
    "持仓期间最高金额",
]


@njit(cache=True)
def expense(delta, reference, volume, paid, valid):
    if not valid:
        return 0.0, 0.0, 0.0, paid
    if not delta:
        return 0.0, 0.0, 0.0, 0.0
    filled = (paid + delta * reference) / (delta + abs(delta) * 0.00075)
    shift = 2.0 * (1.0 + math.sqrt(abs(delta) * reference / max(1.0, 0.001 * volume))) * 0.0001
    before = filled / (1.0 + math.copysign(shift, delta))
    timing = (before - reference) * delta
    impact = (filled - before) * delta
    commission = abs(delta) * filled * 0.00075
    assert abs(timing + impact + commission - paid) < 1.0e-6
    return timing, impact, commission, 0.0


@njit(cache=True)
def details(hour, blocks, orders, reference):
    n = len(reference)
    offset = np.zeros((n, 17))
    line = 0
    for period in range(len(blocks)):
        left, right = blocks[period]
        for col in range(20):
            peer = np.zeros(20)
            costs = np.zeros(4)
            old = 0.0
            avg = 0.0
            carry = 0.0
            begin = -1
            latest = -1
            high = 0.0
            low = 0.0
            max_value = 0.0
            additions = 0
            exits = 0
            for tick in range(left, right + 1):
                final = tick == right
                index = min(tick, right - 1)
                point = int(final)
                base = hour[index, col, point]
                if final:
                    qty = 0.0
                    fees = orders[index, col, 4]
                    usable = True
                else:
                    qty = orders[index, col, 1]
                    fees = orders[index, col, 2]
                    usable = hour[index, col, 5] > 0.0
                    carry += orders[index, col, 3]
                delta = qty - old
                changed = abs(delta) > 1.0e-12
                if changed:
                    loss = expense(delta, base, hour[index, col, 3], fees, usable)
                    sign = 1.0 if old > 0.0 else -1.0
                    closed = min(abs(old), abs(delta)) if old * delta < 0.0 else 0.0
                    ratio = closed / abs(delta)
                    if closed > 0.0:
                        exits += 1
                        fraction = closed / abs(old)
                        peers = 0.0
                        for j in range(20):
                            peers += peer[j] * hour[index, j, point]
                            peer[j] *= 1.0 - fraction
                        market = sign * (peers * fraction - closed * avg)
                        instrument = sign * closed * (base - avg) - market
                        assert line < n
                        row = offset[line]
                        row[0] = market
                        row[1] = instrument
                        for a in range(4):
                            adjusted = costs[a] * fraction + loss[a] * ratio
                            row[a + 2 if a < 3 else 6] = -adjusted
                            costs[a] *= 1.0 - fraction
                        row[5] = -carry * fraction
                        carry *= 1.0 - fraction
                        assert reference[line, 2] == col and reference[line, 3] == sign
                        assert (
                            abs(reference[line, 4] - closed) <= 1.0e-7
                            and abs(reference[line, 5] - avg) <= 1.0e-7
                        )
                        assert abs(row[:7].sum() - reference[line, 11]) < 1.0e-6
                        row[7] = np.argmin(row[:7]) if reference[line, 11] < -1.0e-9 else -1
                        row[8] = begin
                        row[9] = latest
                        row[10] = index
                        row[11] = period
                        row[12] = high
                        row[13] = low
                        row[14] = exits
                        row[15] = additions
                        row[16] = max_value
                        line += 1
                    if old * qty <= 0.0:
                        high, low, max_value = 0.0, 0.0, 0.0
                        begin = tick
                        exits = 0
                        additions = 0
                        avg = 0.0
                        carry = 0.0
                        costs[:] = 0.0
                        peer[:] = 0.0
                    opened = abs(delta) - closed
                    if opened > 1.0e-12 and qty != 0.0:
                        additions += 1
                        latest = tick
                        remaining = max(0.0, abs(old) - closed)
                        avg = (avg * remaining + base * opened) / abs(qty)
                        count = 0
                        for j in range(20):
                            if hour[index, j, 5] > 0.0:
                                count += 1
                        assert count > 0
                        amount = opened * base / count
                        for j in range(20):
                            if hour[index, j, 5] > 0.0:
                                peer[j] += amount / hour[index, j, 0]
                        for j in range(4):
                            costs[j] += loss[j] * (1.0 - ratio)
                    old = qty
                if old != 0.0 and not final:
                    mark = hour[index, col, 1]
                    change = math.copysign(1.0, old) * (mark / avg - 1.0)
                    high = max(high, change)
                    low = min(low, change)
                    max_value = max(max_value, abs(old) * mark)
    assert line == n
    return offset


def detailed(market, raw, statement):
    calculated = details(market.hour, market.spans, raw, statement)
    net = statement[:, 11]
    np.testing.assert_allclose(calculated[:, :7].sum(1), net, rtol=0.0, atol=1.0e-6)
    begin = calculated[:, 8].astype(int)
    end = calculated[:, 10].astype(int)
    assert (begin <= end).all() and (calculated[:, 9] >= begin).all()
    np.testing.assert_array_equal(market.clock[begin], statement[:, 0])
    np.testing.assert_array_equal(market.clock[end], statement[:, 1] // 3600 * 3600)
    assert np.isfinite(calculated).all()
    return calculated
