from __future__ import annotations
import math
import numpy as np
from numba import njit
from sim.rate_fit import friction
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
    trip,
    cap_to,
    restricted,
):
    n, m = closing.shape
    stop_loss, trailing, cooldown, delay, exit_cost = exit_rule
    cut = np.ones(m)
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
        cut[:] = 1.0
        if not resize and trip > 0.0 and idx >= lag:
            last_equity = log[idx - lag, 1]
            for j in range(m):
                q = quantities[j]
                if not q or (restricted == 1 and q > 0) or (restricted == 2 and q < 0):
                    continue
                stake = abs(q) * closing[t - 1 - lag, j]
                if last_equity > 0.0 and stake > last_equity * trip:
                    cut[j] = cap_to * last_equity / stake
                    exit_assets = True
        if resize or exit_assets:
            exposure = 0.0
            for j in range(m):
                previous = quantities[j] * closing[t - 1, j]
                if not valid[t, j] or paused[j] > t:
                    proposed[j] = 0.0
                    continue
                if not resize:
                    proposed[j] = previous if cut[j] >= 1.0 else quantities[j] * cut[j] * prices[t, j]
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
                if valid[t, j] and paused[j] <= t and ((not resize and cut[j] == 1.0) or (keep and safe)):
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


from weekday_protection import CHOICES, allocations, MODES
from weekday_check import sample_month, FEES, LABELS, FOLDER, utc, timestamp, month_edges, write_csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from schedule_profiles import execute as archived


def test(mo, raw, first, lag, active, cost, trip, ceiling, side):
    v = mo.view
    p = v.panel
    phase = first - mo.initial
    log = np.zeros((len(p.time) - first, len(p.symbols) + 2))
    result = rebalance(
        p.open,
        p.close,
        v.volume,
        p.funding,
        np.broadcast_to(p.ticks, p.open.shape),
        v.step,
        v.minimum,
        v.min_amount,
        v.live,
        raw,
        first,
        active,
        10000.0,
        10000.0,
        cost.spread,
        cost.slippage,
        cost.commission,
        lag,
        0.005,
        0.0025,
        0.25,
        (0.0, False, 1, lag, 0.0),
        log,
        trip,
        ceiling,
        side,
    )
    if trip == 0.0:
        ref, values = archived(mo, raw, first, lag, active, 10000.0, cost, False, 48)
        np.testing.assert_array_equal(result[0], values[phase:])
    assert result[6] <= 1.0001
    series = np.r_[np.zeros(phase), result[0]]
    bad = mo.stop_index(phase, 10000.0, series, log)
    if bad < len(series):
        series[bad:] = 0.0
        series[bad] = -10000.0 - series[:bad].sum()
    low = np.min(
        log[:, 0] + np.sum(log[:, 2:] * np.where(log[:, 2:] < 0, p.high[first:], p.low[first:]), axis=1)
    )
    return risk_metrics(PathResult(series, result[2], result[3], result[4], result[7], bad, low), 10000.0)


configs = [
    (0.0, 0.0, 0),
    (0.275, 0.245, 0),
    (0.3, 0.245, 0),
    (0.35, 0.245, 0),
    (0.4, 0.245, 0),
    (0.3, 0.245, 1),
    (0.3, 0.245, 2),
    (0.3, 0.15, 0),
    (0.35, 0.15, 0),
]


def run(bounds):
    tag, mo, raw = sample_month(bounds)
    rows = []
    for phase in range(48):
        first = mo.initial + phase
        current = mo.view.panel.time[first::48]
        weekday = (current // 86400 + 3) % 7
        for group, weak in zip(("个别弱日", "共同弱日"), CHOICES[tag, phase]):
            for lag in (1, 2):
                for method, weights, flags, count in allocations(raw, mo, first, lag, weekday, weak):
                    if method not in (MODES[0], MODES[1], MODES[-1]):
                        continue
                    if (
                        group == "共同弱日"
                        and method != MODES[-1]
                        or group == "个别弱日"
                        and method == MODES[-1]
                    ):
                        continue
                    for trial in (0, 1) if lag == 1 else (2,):
                        for trip, cap, side in configs:
                            path = test(mo, weights, first, lag, flags, FEES[trial], trip, cap, side)
                            rows.append(
                                [
                                    tag,
                                    phase,
                                    group,
                                    method,
                                    LABELS[trial],
                                    trip,
                                    cap,
                                    side,
                                    (bounds[1] - bounds[0]) // 3600,
                                    *path.tolist(),
                                ]
                            )
    print(tag, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as pool:
        records = sum(pool.map(run, month_edges(timestamp("2023-01-01"), timestamp("2026-12-25"))), [])
    write_csv(
        FOLDER / "spikes.csv",
        [
            "月份",
            "相位",
            "依据",
            "方案",
            "情景",
            "触发权重",
            "调整目标",
            "方向",
            "小时",
            "净收益",
            "回撤",
            "费用",
            "资金费",
            "笔数",
            "敞口",
            "耗尽",
            "最低压力估值",
            "负收益",
            "正收益",
        ],
        records,
    )
    print(len(records), sum(r[15] >= 0 for r in records))
