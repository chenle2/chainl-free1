from __future__ import annotations
import math
import numpy as np
from numba import njit
from sim.volume_allocation import match_volume
from pressure_engine import allowance


@njit(cache=True)
def expense(q, ref, price, volume, full):
    impact = 2.0 * (1.0 + math.sqrt(abs(full) * ref / max(1.0, volume * 0.001)))
    fill = price * (1.0 + math.copysign(impact / 10000.0, q))
    return q * fill + abs(q) * fill * 0.00075


@njit(cache=True)
def reconstruct(
    hour, minute, final_tape, lots, spans, net, detail, close, lag, participation, reinvest, start, ceiling
):
    n = hour.shape[0]
    nav = np.zeros((n, 60))
    position = np.zeros((n, 60))
    largest = np.zeros((n, 60))
    turnover = np.zeros(5)
    origin = start
    for m in range(12):
        left = spans[m, 0]
        right = spans[m, 1]
        step = lots[m, 0]
        for t in range(left, right):
            frame = hour[t]
            old = np.zeros(20)
            reserve = np.zeros(20)
            last = t + 1 == right
            if t > left:
                old = detail[t - 1, :, 1].copy()
                reserve = detail[t - 1, :, 4].copy()
            actual = detail[t, :, 1]
            target = detail[t, :, 0]
            prior = np.where(frame[:, 5] > 0.0, old, 0.0)
            changed = np.any(np.abs(target - old) > step * 1.0e-7)
            duration = min(15, (right - t) * 60 - 42 - lag)
            limit = 0.98 * (origin if reinvest else min(origin, ceiling))
            delta = np.zeros((20, duration), dtype=np.int64)
            event = minute[t, :, lag : lag + duration]
            if changed:
                units, _, _, delta, _ = match_volume(
                    prior,
                    target,
                    step,
                    lots[m, 1],
                    lots[m, 2],
                    limit,
                    0.25,
                    participation,
                    event[:, :, 0],
                    event[:, :, 1:3],
                    event[:, :, 3:5],
                )
                assert np.max(np.abs(units - actual) / step) < 1.0e-5
            before = reserve - detail[t, :, 3] - old * frame[:, 6]
            for j in range(20):
                inverse = frame[j, 5] == 0.0
                held = old[j]
                current = actual[j]
                volume = frame[j, 3]
                tick = frame[j, 4]
                balance = before[j]
                change = current - held
                spent = 0.0
                terminal = round(abs(current) / step[j]) if last else 0
                final_expense = 0.0
                if inverse:
                    balance += held * frame[j, 0] - detail[t, j, 2]
                    held = 0.0
                    spent = detail[t, j, 2]
                if not changed and held == 0.0 and current == 0.0 and balance == 0.0:
                    continue
                for k in range(60):
                    if changed and not inverse and lag <= k < lag + duration:
                        trade = delta[j, k - lag]
                        if trade != 0:
                            q = trade * step[j]
                            side = int(q > 0)
                            quote = event[j, k - lag, 3 + side] / event[j, k - lag, 1 + side]
                            amount = expense(q, frame[j, 0], quote, volume, change)
                            balance -= amount
                            spent += amount - q * frame[j, 0]
                            held += q
                            turnover[0] += 1.0
                    if last and k >= 18 and terminal:
                        side = int(current < 0.0)
                        qty = final_tape[m, j, k - 18, side, 0]
                        money = final_tape[m, j, k - 18, side, 1]
                        take = min(terminal, math.floor(qty * participation / step[j] + 1.0e-9))
                        if take:
                            q = -math.copysign(take * step[j], current)
                            amount = expense(q, frame[j, 1], money / qty, volume, current)
                            balance -= amount
                            held += q
                            final_expense += amount - q * frame[j, 1]
                            terminal -= take
                            turnover[1] += 1.0
                    if abs(held) < step[j] * 1e-6:
                        held = 0.0
                    price = close[t, k, j]
                    if not held:
                        nav[t, k] += balance
                    else:
                        assert 0.0 < price < np.inf
                        size = abs(held) * price
                        nav[t, k] += (
                            balance + held * price - allowance(size, price, volume, tick, 2.0, 7.5, 4.0)
                        )
                        position[t, k] += size
                        largest[t, k] = max(largest[t, k], size)
                assert not terminal
                assert abs(held - (0.0 if last else current)) <= step[j] * 1.0e-6
                turnover[2] = max(turnover[2], abs(spent - detail[t, j, 2]))
                if last:
                    turnover[3] = max(turnover[3], abs(final_expense - detail[t, j, 4]))
            turnover[4] = max(turnover[4], abs(nav[t, -1] - net[t]))
            nav[t] += origin
            origin += net[t]
    assert np.max(turnover[2:]) < 1.0e-5
    return nav.ravel(), position.ravel(), largest.ravel(), turnover
