from __future__ import annotations
import math
import numpy as np
from numba import njit
from sim.rate_fit import friction
from sim.strategy_replay import PathResult
from sim.regime_replay import risk_metrics


@njit(cache=True)
def action_path(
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
    transitions,
    log,
):
    n, m = closing.shape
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
        budget = 0.98 * min(available, budget_limit)
        scheduled = active[idx]
        resize = scheduled or gross > available
        differential = transitions[idx].any()
        if resize or exit_assets or differential:
            exposure = 0.0
            committed = 0.0
            for j in range(m):
                previous = quantities[j] * closing[t - 1, j]
                if not valid[t, j]:
                    proposed[j] = 0.0
                    continue
                changed = transitions[idx, j]
                stops += int(changed)
                if not resize and not changed:
                    proposed[j] = previous
                    committed += abs(quantities[j] * prices[t, j])
                    continue
                weight = weights[t - 1 - lag, j] if scheduled or changed else previous / gross
                cap = min(volumes[t - 1 - lag, j] * participation, budget * coin_limit)
                target = min(cap, max(-cap, weight * budget))
                if previous * target > 0 and abs(target - previous) < turn_floor * budget:
                    target = previous
                proposed[j] = target
                exposure += abs(target)
            scale = min(1.0, max(0.0, budget - committed) / max(1.0e-9, exposure))
            current_gross = 0.0
            for j in range(m):
                price = prices[t, j]
                target = proposed[j] * scale
                q = math.copysign(math.floor(abs(target) / price / steps[j] + 1.0e-9) * steps[j], target)
                if abs(q) < minimum[j] or abs(q) * price < notionals[j]:
                    q = 0.0
                keep = scale >= 1.0 - 1.0e-12 and proposed[j] == quantities[j] * closing[t - 1, j]
                safe = abs(quantities[j]) * price <= abs(target) * (1 + min(turn_floor, 0.01))
                if valid[t, j] and ((not resize and not transitions[idx, j]) or (keep and safe)):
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


from weekday_check import sample_month, FEES, LABELS, month_edges, timestamp, write_csv
from recovery_evidence import affected, signals, P, SIDE
from weekday_protection import execute
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

METHODS = ("原计划", "信号解除立即恢复", "再等一小时", "原计划调仓时恢复")


@njit(cache=True)
def intervention(hit, initial, lag, cadence, mode, sign):
    n, m = hit.shape
    result = np.full((n, m), sign / m)
    change = np.zeros((n - initial, m), np.bool_)
    protected = np.zeros(m, np.bool_)
    if mode == 0:
        return result, change
    for t in range(initial + 1, n):
        planned = (t - initial) % cadence == 0
        decision = t - 1 - lag
        for j in range(m):
            reduce = hit[decision, j] > 0
            if mode == 2 and protected[j] and hit[decision - 1, j] > 0:
                reduce = True
            if mode == 3 and protected[j] and not planned:
                reduce = True
            if reduce:
                result[decision, j] *= 0.5
            change[t - initial, j] = protected[j] != reduce
            protected[j] = reduce
    return result, change


def month_paths(bounds):
    tag, market, _ = sample_month(bounds)
    v = market.view
    p = v.panel
    ctx = signals(p, np.full((*p.close.shape, 4), np.nan))
    ticks = np.broadcast_to(p.ticks, p.open.shape)
    hours = len(p.time) - market.initial
    daily = np.zeros((2, 4, 3, hours // 24))
    out = []
    for side, sign in enumerate((1, -1)):
        event = affected(ctx, sign)
        for lag in (1, 2):
            for phase in range(6):
                first = market.initial + phase
                on = np.arange(hours - phase) % 6 == 0
                for i, name in enumerate(METHODS):
                    weights, change = intervention(event, first, lag, 6, i, sign)
                    for k in (0, 1) if lag == 1 else (2,):
                        cost = FEES[k]
                        log = np.zeros((len(on), len(p.symbols) + 2))
                        result = action_path(
                            p.open,
                            p.close,
                            v.volume,
                            p.funding,
                            ticks,
                            v.step,
                            v.minimum,
                            v.min_amount,
                            v.live,
                            weights,
                            first,
                            on,
                            10000.0,
                            10000.0,
                            cost.spread,
                            cost.slippage,
                            cost.commission,
                            lag,
                            0.005,
                            0.0025,
                            0.25,
                            change,
                            log,
                        )
                        net = np.r_[np.zeros(phase), result[0]]
                        cut = market.stop_index(phase, 10000.0, net, log)
                        if cut < len(net):
                            net[cut:] = 0.0
                            net[cut] = -10000.0 - net[:cut].sum()
                        assert np.isfinite(net).all()
                        adverse = np.min(
                            log[:, 0]
                            + np.sum(
                                log[:, 2:] * np.where(log[:, 2:] < 0, p.high[first:], p.low[first:]), axis=1
                            )
                        )
                        values = risk_metrics(
                            PathResult(net, result[2], result[3], result[4], result[7], cut, adverse), 10000.0
                        )
                        if i == 0:
                            check, pnl, _ = execute(market, weights, first, lag, on, 10000.0, cost, 10000.0)
                            np.testing.assert_allclose(net, pnl, atol=1.0e-6, rtol=0)
                            np.testing.assert_allclose(values, check, atol=1.0e-6, rtol=0)
                        out.append(
                            [
                                tag,
                                SIDE[sign],
                                phase,
                                LABELS[k],
                                name,
                                hours,
                                int(change.sum()),
                                result[6],
                                *values.tolist(),
                            ]
                        )
                        daily[side, i, k] += net.reshape(-1, 24).sum(1) / 6.0
    print(tag, len(out), flush=True)
    return out, daily


def main():
    dates = month_edges(timestamp("2023-01-01"), timestamp("2026-12-25"))
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn")) as pool:
        values = list(pool.map(month_paths, dates))
    rows = sum((v[0] for v in values), [])
    assert len(rows) == 6912
    write_csv(
        P / "paths.csv",
        [
            "月",
            "方向",
            "小时",
            "情景",
            "策略",
            "时长",
            "目标变化次数",
            "最高名义仓位比",
            "净收益",
            "回撤",
            "交易成本",
            "资金费支出",
            "成交次数",
            "平均持仓",
            "耗尽时点",
            "最不利净值",
            "负收益",
            "正收益",
        ],
        rows,
    )
    days = np.concatenate([v[1] for v in values], axis=3)
    summary = []
    rng = np.random.default_rng(205178)
    for period, start, end in (("2023至2025", 0, 1096), ("2026", 1096, 1454), ("全部", 0, 1454)):
        n = end - start
        time = (rng.integers(n, size=(5000, (n + 27) // 28, 1)) + np.arange(28)) % n
        counts = np.stack([np.bincount(v, minlength=n) for v in time.reshape(5000, -1)[:, :n]])
        for side, sign in enumerate((1, -1)):
            sample = days[side, :, :, start:end]
            for i, key in enumerate(METHODS):
                delta = sample[i] - sample[0]
                comparison = sample[i] - sample[1]
                lo, hi = np.quantile(counts @ delta[0] / (n * 24), [0.025, 0.975])
                a, b = np.quantile(counts @ comparison[0] / (n * 24), [0.025, 0.975])
                actual = [
                    r
                    for r in rows
                    if r[1] == SIDE[sign]
                    and r[4] == key
                    and r[3] == LABELS[0]
                    and (period == "全部" or (period == "2026") == r[0].startswith("2026"))
                ]
                assert np.isclose(sum(r[8] for r in actual) / 6, sample[i, 0].sum())
                summary.append(
                    [
                        period,
                        SIDE[sign],
                        key,
                        n * 24,
                        *list(sample[i].mean(1) / 24),
                        *list(delta.mean(1) / 24),
                        lo,
                        hi,
                        *list(comparison.mean(1) / 24),
                        a,
                        b,
                        max(r[9] for r in actual),
                        sum(r[10] for r in actual) / 6 / n / 24,
                        sum(r[11] for r in actual) / 6 / n / 24,
                        sum(r[12] for r in actual) / 6 / n / 24,
                        sum(r[13] * r[5] for r in actual) / 6 / n / 24,
                        sum(r[14] >= 0 for r in actual),
                    ]
                )
    write_csv(
        P / "policy.csv",
        [
            "期间",
            "方向",
            "策略",
            "自然小时",
            "每小时净收益",
            "成本升高",
            "信息延迟",
            "相对原计划",
            "成本增量",
            "延迟增量",
            "下界",
            "上界",
            "相对立即恢复",
            "成本增量",
            "延迟增量",
            "下界",
            "上界",
            "最差月内回撤",
            "时均交易成本",
            "时均资金费支出",
            "时均成交数",
            "平均名义敞口",
            "耗尽次数",
        ],
        summary,
    )
    print(len(rows), len(summary), max(r[7] for r in rows), sum(r[14] >= 0 for r in rows))


if __name__ == "__main__":
    main()
