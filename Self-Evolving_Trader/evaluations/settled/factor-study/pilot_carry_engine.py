from __future__ import annotations
import math
import numpy as np
from numba import njit


@njit(cache=True)
def price(px, tick, qty, turnover, direction, slip):
    if not 0.0 < px < np.inf or not 0.0 < qty < np.inf or not 0.0 < turnover < np.inf:
        return 0.0
    avg = turnover / qty
    return avg + direction * (max(0.0002 * avg, 0.5 * tick) + slip * avg)


@njit(cache=True)
def matched(start, end, spot, perp, mark, rate, monthly, entry, exit_, spot_rule, opt):
    wallet, cap, lag, leverage, spot_fee, perp_fee, slip, stop = opt
    step, minimum, spot_tick, threshold = spot_rule
    n = end - start
    history = np.full(n, np.nan)
    daily = np.zeros((n // 1440, 7))
    active = 0.0
    holding = 0.0
    hedged = 0.0
    pending = 0.0
    direction = 0
    share_cost = 0.0
    risk_entry = 0.0
    opened = -1
    close_at = -1
    drawdown = False
    cash = wallet
    origin = wallet
    equity = wallet
    day = -1
    count = 0
    moves = np.zeros((n // 1440 * 5 + 20, 11))
    cushion = 100.0
    low_cash = wallet
    for i in range(start, end):
        pos = i - start
        j = pos // 1440
        h = i // 60
        minutes = i % 1440
        current = (i + 480) // 1440
        if current != day:
            day = current
            origin = equity
            drawdown = False
        if not minutes:
            daily[j, 0] = equity
        pstep, pminimum, notional, tick = monthly[h]
        latest = spot[i]
        contract = perp[i]
        reference = mark[i]
        if i % 60 == 0 and hedged > 0.0:
            income = hedged * rate[h]
            cash += income
            daily[j, 1] += income
        if minutes == 135 and direction == 2 and exit_[i // 1440]:
            direction = 3
            close_at = i
        if direction == 3 and i >= close_at:
            px = price(contract[0], tick, contract[2], contract[4], 1, slip)
            if px > 0.0 and hedged <= 0.01 * contract[2]:
                cost = hedged * px * perp_fee
                cash += hedged * (risk_entry - px) - cost
                daily[j, 2] += cost
                moves[count] = np.array(
                    [
                        float(i),
                        3.0,
                        hedged,
                        px,
                        cost,
                        cash,
                        holding,
                        hedged,
                        risk_entry,
                        equity,
                        float(opened),
                    ]
                )
                count += 1
                hedged = 0.0
                direction = 4
                close_at = i + int(lag)
            else:
                daily[j, 3] += 1.0
        exited = False
        if direction == 4 and i >= close_at:
            qty = math.floor(holding / step + 1.0e-8) * step
            size = latest[4] - latest[6]
            turnover = latest[5] - latest[7]
            px = price(latest[3], spot_tick, size, turnover, -1, slip)
            if px > 0.0 and qty >= minimum and qty * px >= threshold and qty <= 0.01 * size:
                cost = qty * px * spot_fee
                cash += qty * px - cost
                daily[j, 2] += cost
                holding -= qty
                moves[count] = np.array(
                    [float(i), 4.0, qty, px, cost, cash, holding, hedged, share_cost, equity, float(opened)]
                )
                count += 1
                direction = 0
                active = 0.0
                exited = True
            else:
                daily[j, 3] += 1.0
        if not direction and not exited and minutes == 135 and entry[i // 1440] and not drawdown:
            ref = spot[i - 1, 3]
            f = perp[i - 1, 0]
            if ref > 0.0 and f > 0.0 and f / ref >= 0.999:
                lots = math.floor((cap - step * ref) * (1.0 - spot_fee) / max(ref, f) / pstep + 1.0e-9)
                q = lots * pstep
                ask = math.ceil(q / (1.0 - spot_fee) / step - 1.0e-9) * step
                px = price(latest[3], spot_tick, latest[6], latest[7], 1, slip)
                if (
                    q > 0.0
                    and q >= pminimum
                    and q * f >= notional * 1.001
                    and px > 0.0
                    and threshold <= ask * px <= cap
                    and ask <= 0.01 * latest[6]
                    and px <= ref * 1.0025
                    and cash > ask * px + q * f / leverage + 3.0
                ):
                    amount = ask * px
                    cash -= amount
                    active = ask * (1.0 - spot_fee)
                    holding += active
                    pending = q
                    opened = i
                    share_cost = px
                    direction = 1
                    daily[j, 2] += amount * spot_fee
                    moves[count] = np.array(
                        [
                            float(i),
                            1.0,
                            ask,
                            px,
                            amount * spot_fee,
                            cash,
                            holding,
                            hedged,
                            px,
                            equity,
                            float(opened),
                        ]
                    )
                    count += 1
        if direction == 1 and i >= opened + int(lag):
            assert active + 1.0e-10 >= pending
            px = price(contract[0], tick, contract[1], contract[3], -1, slip)
            if (
                px > 0.0
                and px * pending >= notional
                and pending <= 0.01 * contract[1]
                and pending * px / leverage + 2.0 < cash
                and not drawdown
            ):
                hedged = pending
                pending = 0.0
                risk_entry = px
                fee = px * hedged * perp_fee
                cash -= fee
                daily[j, 2] += fee
                moves[count] = np.array(
                    [float(i), 2.0, hedged, px, fee, cash, holding, hedged, px, equity, float(opened)]
                )
                count += 1
                direction = 2
            else:
                direction = 4
                close_at = i + 1
                daily[j, 3] += 1.0
        booked = 0.0
        absent = False
        if holding > 0.0:
            if latest[3] > 0.0:
                booked += (
                    holding
                    * (latest[3] * (1.0 - slip) - max(0.0002 * latest[3], 0.5 * spot_tick))
                    * (1.0 - spot_fee)
                )
            else:
                absent = True
        if hedged > 0.0:
            high = reference[1]
            low = reference[2]
            mid = reference[3]
            if 0.0 < low <= mid <= high:
                effective = mid * (1.0 + slip) + max(0.0002 * mid, 0.5 * tick)
                booked += hedged * (risk_entry - effective * (1.0 + perp_fee))
                pressure = (risk_entry / leverage + risk_entry - high) / high - perp_fee - slip
                cushion = min(cushion, pressure)
                if (high >= 1.3 * risk_entry or low <= 0.65 * risk_entry) and direction == 2:
                    direction = 3
                    close_at = i + 1
            else:
                absent = True
            daily[j, 4] += 1.0
        if direction in (1, 4):
            daily[j, 5] += 1.0
        if not absent:
            equity = cash + booked
            assert equity > 0.0 and cash > 0.0
            low_cash = min(low_cash, cash)
            history[pos] = equity
            if origin - equity >= stop:
                drawdown = True
                if direction == 2:
                    direction = 3
                    close_at = i + 1
            daily[j, 6] = max(daily[j, 6], origin - equity)
    assert not np.isnan(history[-1])
    return equity, history, daily, moves[:count], cushion, low_cash, holding, hedged
