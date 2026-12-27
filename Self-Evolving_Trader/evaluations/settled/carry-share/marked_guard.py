import math
from numba import njit
import numpy as np
from sim.rate_fit import friction


@njit(cache=True)
def intrabar(
    prices,
    closing,
    volumes,
    carry,
    ticks,
    steps,
    minimum,
    notionals,
    valid,
    weights,
    first,
    stride,
    capital,
    budget_limit,
    spread,
    slip,
    commission,
    lag,
    turn_floor,
    participation,
    coin_limit,
    exit_rule,
    log,
    minute,
    origin,
    stats,
    wait,
    guard,
    participation_1m,
    unavailable,
    receipts,
):
    n, m = closing.shape
    guard_mode, activate, giveback = guard
    locked = np.full(m, -1, dtype=np.int64)
    pending = np.full(m, -1, dtype=np.int64)
    peaks = np.zeros(m)
    starts = np.zeros(m)
    minute_peak = capital
    stats[7] = capital
    stats[8] = capital
    base_equity = capital
    best_portfolio = 0.0
    exiting = False
    if minute.shape[0] != n - origin or first < origin or wait < 1 or not 0.0 < participation_1m <= 0.05:
        raise ValueError("分钟数据未对齐、延迟不足或参与率超限")
    stop_loss, trailing, cooldown, delay, exit_cost = exit_rule
    tracked = np.zeros(m)
    entered = np.zeros(m, dtype=np.int64)
    paused = np.zeros(m, dtype=np.int64)
    stops = 0
    quantities = np.zeros(m)
    proposed = np.zeros(m)
    pnl = np.zeros(n - first)
    cash = capital
    nav = capital
    peak = nav
    dd = 0.0
    fees = 0.0
    funding = 0.0
    trades = 0
    peak_gross = 0.0
    turnover = 0.0
    gross_sum = 0.0
    for t in range(first, n):
        idx = t - first
        # 本期资金费发布前已经定仓，净值取上一期结算值。
        available = max(0.0, nav)
        gross = 0.0
        exit_assets = False
        for j in range(m):
            qty = quantities[j]
            if not qty:
                continue
            charge = qty * carry[t, j]
            cash -= charge
            funding += charge
            gross += abs(qty) * closing[t - 1, j]
            if not valid[t, j]:
                exit_assets = True
            observed = t - 1 - delay
            if stop_loss <= 0 or observed < entered[j]:
                continue
            mark = closing[observed, j]
            if trailing:
                tracked[j] = max(mark, tracked[j]) if qty > 0 else min(mark, tracked[j])
            direction = 1.0 if qty > 0 else -1.0
            if direction * (mark - tracked[j]) <= -tracked[j] * stop_loss:
                paused[j] = t + cooldown
                exit_assets = True
                stops += 1
        budget = 0.98 * min(available, budget_limit)
        scheduled = idx % stride == 0
        resize = scheduled or gross > available
        if resize or exit_assets:
            exposure = 0.0
            for j in range(m):
                previous = quantities[j] * closing[t - 1, j]
                if not valid[t, j] or paused[j] > t:
                    proposed[j] = 0.0
                    continue
                if not resize:
                    proposed[j] = previous
                    continue
                weight = weights[t - 1 - lag, j] if scheduled else previous / gross
                cap = min(volumes[t - 1 - lag, j] * participation, budget * coin_limit)
                target = min(cap, max(-cap, weight * budget))
                if previous * target > 0 and abs(target - previous) < turn_floor * budget:
                    target = previous
                proposed[j] = target
                exposure += abs(target)
            scale = min(1.0, budget / max(1.0e-9, exposure))
            current_gross = 0.0
            for j in range(m):
                price = prices[t, j]
                target = proposed[j] * scale
                q = math.copysign(math.floor(abs(target) / price / steps[j] + 1.0e-9) * steps[j], target)
                if abs(q) < minimum[j] or abs(q) * price < notionals[j]:
                    q = 0.0
                keep = scale >= 1.0 - 1.0e-12 and proposed[j] == quantities[j] * closing[t - 1, j]
                safe = abs(quantities[j]) * price <= abs(target) * (1 + min(turn_floor, 0.01))
                if valid[t, j] and paused[j] <= t and (not resize or (keep and safe)):
                    q = quantities[j]
                held = quantities[j]
                delta = abs(q - held)
                increasing = q * held >= 0.0 and abs(q) > abs(held)
                if delta < minimum[j] - 1e-6 * steps[j] or (increasing and delta * price < notionals[j]):
                    q = held
                amount = abs(q - held) * price
                if amount > 1.0e-7:
                    cost = friction(
                        amount, price, ticks[t, j], volumes[t - 1 - lag, j], spread, slip, commission
                    )
                    if not valid[t, j]:
                        cost += amount * 0.002
                    if paused[j] > t:
                        cost += amount * exit_cost / 10000
                    if q * held <= 0.0:
                        tracked[j] = price
                        entered[j] = t
                    cash -= (q - quantities[j]) * price + cost
                    fees += cost
                    trades += 1
                    turnover += amount
                    quantities[j] = q
                current_gross += abs(quantities[j]) * price
            if current_gross > 0.0 and available > 0.0:
                peak_gross = max(peak_gross, current_gross / available)
        if scheduled:
            base_equity = available
            best_portfolio = 0.0
            exiting = False
            for j in range(m):
                if pending[j] >= 0 and quantities[j]:
                    stats[5] += abs(quantities[j]) * prices[t, j]
                locked[j] = -1
                pending[j] = -1
                starts[j] = prices[t, j]
                peaks[j] = 0.0
        rows = t - origin
        ready = 0
        if resize:
            for j in range(m):
                if not quantities[j]:
                    continue
                start_j = 0
                while start_j < 60 and minute[rows, start_j, j, 2] == 0.0:
                    start_j += 1
                ready = max(ready, start_j)
        if unavailable[rows]:
            ready = 60
        if ready:
            for j in range(m):
                stats[9] += abs(quantities[j]) * prices[t, j] * ready / 60.0
        for u in range(ready, 60):
            now = idx * 60 + u
            low_nav = nav_minute = cash
            held_gross = 0.0
            for j in range(m):
                qty = quantities[j]
                if qty == 0.0:
                    continue
                final = minute[rows, u, j, 0]
                if final <= 0.0:
                    raise ValueError("持仓期间的分钟价格缺失")
                adverse = minute[rows, u, j, 3 if qty < 0.0 else 4]
                low_nav += qty * adverse
                if 0 <= pending[j] <= now:
                    vwap = minute[rows, u, j, 1]
                    size = minute[rows, u, j, 2]
                    lots = min(abs(qty), math.floor(size * participation_1m / steps[j] + 1.0e-9) * steps[j])
                    if (
                        minimum[j] <= abs(qty)
                        and 1.0e-7 * steps[j] < abs(qty) - lots < minimum[j] - 1.0e-7 * steps[j]
                    ):
                        lots = abs(qty) - minimum[j]
                    if lots >= minimum[j] - 1.0e-7 * steps[j]:
                        amount = lots * vwap
                        supply = min(volumes[t - 1 - lag, j], size * vwap * 60.0)
                        cost = friction(amount, vwap, ticks[t, j], supply, spread, slip, commission)
                        delta = -math.copysign(lots, qty)
                        change = -delta * vwap - cost
                        if locked[j] >= 0:
                            k = locked[j]
                            receipts[k, j, 5] += -delta
                            receipts[k, j, 6] += -delta * vwap
                            receipts[k, j, 7] += cost
                            if receipts[k, j, 8] == 0.0:
                                receipts[k, j, 8] = now
                            receipts[k, j, 9] = now
                            receipts[k, j, 10] += 1
                        low_nav += min(0.0, change + delta * adverse)
                        cash += change
                        nav_minute += change
                        qty += delta
                        if abs(qty) < 1.0e-7 * steps[j]:
                            qty = 0.0
                            pending[j] = -1
                        quantities[j] = qty
                        trades += 1
                        turnover += amount
                        fees += cost
                        stats[1] += 1
                        stats[2] += amount
                        stats[3] += cost
                        if pending[j] >= 0:
                            stats[4] += 1
                    else:
                        stats[6] += 1
                if qty == 0.0:
                    continue
                amount = abs(qty) * final
                held_gross += amount
                nav_minute += qty * final - friction(
                    amount, final, ticks[t, j], volumes[t - 1 - lag, j], spread, slip, commission
                )
                if pending[j] < 0 and (guard_mode == 1 or guard_mode == 3):
                    earned = (final / starts[j] - 1.0) * (1.0 if qty > 0 else -1.0)
                    peaks[j] = max(earned, peaks[j])
                    event = (
                        (peaks[j] >= activate and peaks[j] - earned >= giveback)
                        if guard_mode == 1
                        else earned <= -activate
                    )
                    if event:
                        pending[j] = now + 1 + wait
                        stats[0] += 1
                        locked[j] = idx
                        receipts[idx,j,0] = now+1
                        receipts[idx,j,1] = qty
                        receipts[idx,j,2] = starts[j]
                        receipts[idx,j,3] = peaks[j]
                        receipts[idx,j,4] = final
            stats[7] = min(low_nav, stats[7])
            stats[8] = min(nav_minute, stats[8])
            stats[9] += held_gross / 60.0
            minute_peak = max(minute_peak, nav_minute)
            stats[10] = max(stats[10], 1.0 - nav_minute / minute_peak)
            if low_nav <= 0.0 or nav_minute <= 0.0:
                stats[11] = idx * 60 + u + 1
                pnl[idx] = -nav
                return pnl, 1.0, fees, funding, trades, turnover, peak_gross, gross_sum, stops
            if not exiting and held_gross > 0 and (guard_mode == 2 or guard_mode == 4):
                change = nav_minute / base_equity - 1.0
                best_portfolio = max(best_portfolio, change)
                event = (
                    (best_portfolio >= activate and best_portfolio - change >= giveback)
                    if guard_mode == 2
                    else change <= -activate
                )
                if event:
                    exiting = True
                    for j in range(m):
                        if quantities[j] != 0.0:
                            pending[j] = now + 1 + wait
                            stats[0] += 1
            if t + 1 == n and u == 59:
                for j in range(m):
                    if pending[j] >= 0:
                        stats[5] += abs(quantities[j]) * minute[rows, u, j, 0]
        if log.shape[0]:
            log[idx, 0] = cash
            log[idx, 1] = available
            log[idx, 2:] = quantities
        end_nav = cash
        gross = 0.0
        reserve = 0.0
        for j in range(m):
            if quantities[j] == 0.0:
                continue
            price = closing[t, j]
            amount = abs(quantities[j]) * price
            gross += amount
            end_nav += quantities[j] * price
            reserve += friction(amount, price, ticks[t, j], volumes[t - 1 - lag, j], spread, slip, commission)
        gross_sum += gross
        end_nav -= reserve
        if end_nav <= 0.0:
            stats[11] = (idx + 1) * 60
            pnl[idx] = -nav
            return pnl, 1.0, fees, funding, trades, turnover, peak_gross, gross_sum, stops
        pnl[idx] = end_nav - nav
        nav = end_nav
        peak = max(peak, nav)
        dd = max(dd, 1 - nav / peak)
    return pnl, dd, fees + reserve, funding, trades, turnover, peak_gross, gross_sum, stops

