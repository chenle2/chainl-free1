from __future__ import annotations
import math
import numpy as np
from numba import njit
from sim.rate_fit import friction, inventory
from sim.strategy_replay import PathResult
from sim.regime_replay import risk_metrics


@njit(cache=True)
def rebalance(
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
    active,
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
):
    n, m = closing.shape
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
        scheduled = active[idx]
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
            pnl[idx] = -nav
            return pnl, 1.0, fees, funding, trades, turnover, peak_gross, gross_sum, stops
        pnl[idx] = end_nav - nav
        nav = end_nav
        peak = max(peak, nav)
        dd = max(dd, 1 - nav / peak)
    return pnl, dd, fees + reserve, funding, trades, turnover, peak_gross, gross_sum, stops


def execute(month, raw, start, lag, active, bound, cost, check, period):
    v = month.view
    ref = v.panel
    log = np.zeros((len(v.panel.time) - start, len(v.panel.symbols) + 2))
    if len(active) != len(log) or not active[0] or lag < 1:
        raise ValueError("交易时钟无效")
    result = rebalance(
        ref.open,
        ref.close,
        v.volume,
        ref.funding,
        np.broadcast_to(ref.ticks, ref.open.shape),
        v.step,
        v.minimum,
        v.min_amount,
        v.live,
        raw,
        start,
        active,
        10000.0,
        bound,
        cost.spread,
        cost.slippage,
        cost.commission,
        lag,
        0.005,
        0.0025,
        0.25,
        (0.0, False, 1, lag, 0.0),
        log,
    )
    if check:
        control, ledger = inventory(v, raw, start, period, 10000.0, bound, cost, lag, 0.005, 0.0025, 0.25)
        np.testing.assert_array_equal(ledger, log)
        np.testing.assert_array_equal(result[0], control[0])
        np.testing.assert_array_equal(result[1:8], control[1:])
    phase = start - month.initial
    curve = np.r_[np.zeros(phase), result[0]]
    stop = month.stop_index(phase, 10000.0, curve, log)
    minimum = np.min(
        log[:, 0] + np.sum(log[:, 2:] * np.where(log[:, 2:] < 0.0, ref.high[start:], ref.low[start:]), axis=1)
    )
    if stop < len(curve):
        curve[stop:] = 0.0
        curve[stop] = -10000.0 - curve[:stop].sum()
    if result[6] > 1.0001:
        raise ValueError("仓位超过净值")
    return risk_metrics(
        PathResult(curve, result[2], result[3], result[4], result[7], stop, minimum), 10000.0
    ), curve
