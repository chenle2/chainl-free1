from __future__ import annotations
import math
import numpy as np
from numba import njit


def trend(close):
    days = len(close)
    high = np.zeros((days, 4), dtype=bool)
    values = np.zeros((days, 12), dtype=np.int16) - 1
    momentum = np.zeros((days, 4))
    for d in range(200, days):
        part = close[d - 200 : d]
        if not np.isfinite(part).all() or np.min(part) <= 0.0:
            continue
        price = part[-1]
        month = price / part[-29] - 1.0
        quarter = price / part[-91] - 1.0
        fast = part[-50:].mean(0)
        medium = part[-100:].mean(0)
        avg = part.mean(0)
        eligible = (price > avg) & (month > 0.0)
        high[d] = eligible
        momentum[d] = month
        for index, symbol in [(0, 0), (6, 1), (7, 2), (8, 3)]:
            if eligible[symbol]:
                values[d, index] = symbol
        for index, ma in [(1, avg), (2, medium), (3, fast)]:
            if price[0] > ma[0]:
                values[d, index] = 0
        if price[0] > part[-56:-1, 0].max() or (values[d - 1, 4] == 0 and price[0] >= part[-21:-1, 0].min()):
            values[d, 4] = 0
        if price[0] > fast[0] > medium[0] > avg[0]:
            values[d, 5] = 0
        if eligible.any():
            first = np.where(eligible, month, -np.inf)
            values[d, 9] = int(np.argmax(first))
            volatility = np.diff(np.log(part[-29:]), axis=0).std(0)
            second = np.where(eligible, (month + 0.5 * quarter) / np.maximum(volatility, 0.001), -np.inf)
            values[d, 10] = int(np.argmax(second))
        values[d, 11] = 0
    return values, high, momentum


@njit(cache=True)
def evaluate(
    start, close, data, step, tick, minimum, signals, rule, lag, sl, fee, extra, cash, capital, stop
):
    n = close - start
    qty = np.zeros(4)
    last = np.zeros(4)
    stake = np.zeros(4)
    records = np.zeros((n // 1440 * 2 + 8, 13))
    output = np.zeros((n // 1440, 9))
    curve = np.empty(n)
    index = 0
    day = -1
    upper = cash
    locked = False
    value = cash
    holds = -1
    failed = 0
    max_loss = 0.0
    halted = 0
    crossed = 0
    timeout = -1
    reason = 0
    skipped = 0
    for i in range(start, close):
        minute = i % 1440
        period = (i + 480) // 1440
        if period != day:
            day = period
            upper = value
            locked = False
        bucket = (i - start) // 1440
        if minute == 0:
            output[bucket, 0] = value
        now = i - start
        target = signals[i // 1440, rule]
        due = minute == 120 + lag
        if due and holds >= 0 and target != holds and not reason:
            reason = 1
        if locked and holds >= 0 and not reason:
            reason = 3
        just_exited = False
        if holds >= 0 and reason:
            j = holds
            row = data[i, j]
            volume = row[4] - row[6]
            if volume > 0.0:
                price = (row[5] - row[7]) / volume
                execution = price * (1.0 - extra) - max(price * 0.0002, tick[j] * 0.5)
                if reason == 2:
                    execution = min(execution, stake[j] * (1.0 - sl))
                requested = math.floor(qty[j] / step[j] + 1.0e-9) * step[j]
                if execution * requested >= minimum[j] and requested <= volume * 0.01:
                    paid = execution * requested * fee
                    cash += execution * requested - paid
                    qty[j] -= requested
                    if abs(qty[j]) < step[j] * 1.0e-8:
                        qty[j] = 0.0
                    output[bucket, 2] += paid
                    records[index] = np.array(
                        [
                            float(i),
                            float(j),
                            float(reason),
                            -requested,
                            execution,
                            paid,
                            cash,
                            qty[j],
                            stake[j],
                            float(target),
                            value,
                            float(timeout),
                            volume,
                        ]
                    )
                    index += 1
                    holds = -1
                    reason = 0
                    timeout = -1
                    just_exited = True
                else:
                    failed += 1
            else:
                failed += 1
        if due and holds < 0 and target >= 0 and not locked and not just_exited:
            j = target
            mark = data[i - 1, j, 3]
            buyer = data[i, j, 6]
            if mark > 0.0 and buyer > 0.0 and cash >= capital:
                price = data[i, j, 7] / buyer
                px = price * (1.0 + extra) + max(price * 0.0002, tick[j] * 0.5)
                order = math.floor(capital / (mark * 1.0025) / step[j] + 1.0e-9) * step[j]
                if px <= mark * 1.0025 and order * px >= minimum[j] and order <= buyer * 0.01:
                    paid = px * order * fee
                    cash -= px * order
                    qty[j] += order * (1.0 - fee)
                    stake[j] = px
                    holds = j
                    output[bucket, 2] += paid
                    records[index] = np.array(
                        [
                            float(i),
                            float(j),
                            0.0,
                            order,
                            px,
                            paid,
                            cash,
                            qty[j],
                            stake[j],
                            float(target),
                            value,
                            -1.0,
                            buyer,
                        ]
                    )
                    index += 1
                else:
                    skipped += 1
            else:
                skipped += 1
        value = cash
        good = True
        for j in range(4):
            if qty[j] <= 0.0:
                continue
            row = data[i, j]
            if not np.isfinite(row[3]):
                good = False
                value += last[j]
                continue
            last[j] = qty[j] * (row[3] * (1 - extra) - max(0.0002 * row[3], tick[j] * 0.5)) * (1 - fee)
            value += last[j]
            if holds == j:
                if row[2] <= stake[j] * (1.0 - sl) and not reason and rule != 11:
                    reason = 2
                    timeout = i
                output[bucket, 4] += 1.0
                output[bucket, 5] = max(output[bucket, 5], last[j])
        if good:
            max_loss = max(max_loss, upper - value)
            if upper - value >= stop and not locked and rule != 11:
                locked = True
                halted += 1
            curve[now] = value
        else:
            curve[now] = np.nan
            crossed += 1
        output[bucket, 1] = value
        output[bucket, 3] = cash
        output[bucket, 6] += float(1 if locked else 0)
        output[bucket, 7] = value - cash
        output[bucket, 8] = max(output[bucket, 8], upper - value)
    unmarketable = 0.0
    sold = cash
    for j in range(4):
        if qty[j] <= 0.0:
            continue
        scale = math.floor(qty[j] / step[j] + 1.0e-10) * step[j]
        price = data[close - 1, j, 3]
        cost = (price * (1.0 - extra) - max(price * 0.0002, tick[j] * 0.5)) * (1.0 - fee)
        value_now = scale * cost
        if scale * price >= minimum[j]:
            sold += value_now
        else:
            unmarketable += last[j]
    return output, curve, records[:index], qty, sold, unmarketable, failed, max_loss, halted, crossed, skipped
