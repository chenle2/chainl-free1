import math
import numpy as np
from sim.basket import utc
from sim.rate_fit import month_edges
from sim.rate_audit import estimate
from matched_fills import Shortfall


def path(view, model, begin, end, decisions, scheduled_weights, reprice, phase, balance):
    if type(phase) is not int or phase < 0:
        raise ValueError("月初推迟时间必须是非负整数小时")
    unit = model["capital"]
    cost = model["scenario"]["costs"]
    capital = balance
    starts = {}
    jump = None
    opening = None
    rows = []
    trades = []
    contributions = {}
    for lo, hi in month_edges(begin, end):
        assert (lo, hi) == (begin, end)
        p = view.panel
        before = 40 * 24
        if before + phase >= len(p.time):
            raise ValueError("首笔交易已超过月度评估区间")
        assert len(scheduled_weights) == len(p.time) - before and decisions.shape == p.close.shape
        increments = np.broadcast_to(p.ticks, p.open.shape)
        previous = p.close[before - 1]
        held = np.zeros(len(p.symbols))
        reserve = np.zeros_like(held)
        for k, ts in enumerate(p.time[before:]):
            i = before + k
            op, close = p.open[i], p.close[i]
            tick = increments[i]
            cutoff = i - 1 - model["lag_hours"]
            volume = view.volume[cutoff]
            funding = held * p.funding[i]
            prior = held * (op - previous) + reserve - funding
            available = max(0.0, capital)
            limit = 0.98 * (available if model.get("reinvest") else min(available, unit))
            valid = view.live[i]
            q = held.copy()
            amounts = held * previous
            gross = np.sum(abs(amounts))
            scheduled = bool(scheduled_weights[k])
            if scheduled:
                opening = q.copy()
            if k >= phase + 2 and (k - phase) % 48 == 2:
                assert not scheduled and jump is not None and opening is not None
                starts[k] = (
                    capital,
                    held.copy(),
                    reserve.copy(),
                    jump.copy(),
                    opening.copy(),
                    bool(gross > available),
                )
            if scheduled or gross > available:
                w = decisions[cutoff] if scheduled else amounts / gross
                cap = np.minimum(volume * 0.0025, limit * 0.25)
                targets = np.clip(w * limit, -cap, cap)
                same = (amounts * targets > 0) & (abs(targets - amounts) < model["threshold"] * limit)
                targets[same] = amounts[same]
                targets[~valid] = 0.0
                scale = min(1.0, limit / max(1.0e-9, np.sum(abs(targets))))
                unchanged = (scale >= 1.0 - 1.0e-12) & (targets == amounts)
                targets *= scale
                q = np.sign(targets) * np.floor(abs(targets) / op / view.step + 1.0e-9) * view.step
                q[(abs(q) < view.minimum) | (abs(q) * op < view.min_amount)] = 0.0
                safe = abs(held) * op <= abs(targets) * (1 + min(model["threshold"], 0.01))
                q[unchanged & safe] = held[unchanged & safe]
            q[~valid] = 0.0
            diff = abs(q - held)
            increase = (q * held >= 0.0) & (abs(q) > abs(held))
            excluded = (diff < view.minimum - 1e-6 * view.step) | (increase & (diff * op < view.min_amount))
            q[excluded] = held[excluded]
            if np.any(abs(q - held) > view.step * 1.0e-7):
                q = reprice.assign(int(ts), view, i, limit, held, q)
            trade = (q - held) * op
            fee = estimate(abs(trade), op, volume, tick, cost) + abs(trade) * 0.002 * (~valid)
            reserve = estimate(abs(q) * close, close, volume, tick, cost)
            if reprice is not None:
                for j in np.flatnonzero(abs(trade) > 1.0e-7):
                    fee[j] = reprice(
                        int(ts),
                        p.symbols[j],
                        float(q[j] - held[j]),
                        float(op[j]),
                        float(volume[j]),
                        float(fee[j]),
                        bool(valid[j]),
                    )
                if i + 1 == len(p.time):
                    for j in np.flatnonzero(q):
                        reserve[j] = reprice(
                            int(hi - 1),
                            p.symbols[j],
                            float(-q[j]),
                            float(close[j]),
                            float(volume[j]),
                            float(reserve[j]),
                            True,
                        )
            net = prior + q * (close - op) - fee - reserve
            if scheduled:
                jump = net.copy()
            capital += net.sum()
            if capital <= 0:
                raise Shortfall(f"可平仓净值耗尽 {utc(ts)}")
            assert not reprice.pending
            for j in np.flatnonzero(abs(trade) > 1.0e-7):
                trades.append(
                    [
                        utc(ts),
                        p.symbols[j],
                        float(q[j] - held[j]),
                        float(op[j]),
                        float(fee[j]),
                        float(volume[j]),
                        float(tick[j]),
                    ]
                )
            for s, v in zip(p.symbols, net):
                contributions[s] = contributions.get(s, 0.0) + float(v)
            rows.append(
                [
                    utc(ts),
                    float(net.sum()),
                    float(capital),
                    float(abs(q) @ close),
                    float(fee.sum()),
                    float(funding.sum()),
                    float(reserve.sum()),
                ]
            )
            held = q
            previous = close
        for j in np.flatnonzero(abs(held) > 0):
            trades.append(
                [
                    utc(hi - 1),
                    p.symbols[j],
                    float(-held[j]),
                    float(previous[j]),
                    float(reserve[j]),
                    float(volume[j]),
                    float(tick[j]),
                ]
            )
    return rows, trades, contributions, starts


def evaluate(view, model, reprice, basis, offset, picks, shares):
    p = view.panel
    before = 40 * 24
    unit = model["capital"]
    cost = model["scenario"]["costs"]
    capital, position, accrual, _start, _prior, restore = basis
    assert not restore
    held = position.copy()
    previous = p.close[before + offset - 1]
    reserve = accrual.copy()
    increments = np.broadcast_to(p.ticks, p.open.shape)
    automatic = 0
    results = []
    hi = int(p.time[-1] + 3600)
    length = min(46, len(p.time) - before - offset - 1)
    for k in range(offset, offset + length):
        ts = p.time[before + k]
        i = before + k
        op, close = p.open[i], p.close[i]
        tick = increments[i]
        cutoff = i - 1 - model["lag_hours"]
        volume = view.volume[cutoff]
        funding = held * p.funding[i]
        prior = held * (op - previous) + reserve - funding
        available = max(0.0, capital)
        limit = 0.98 * (available if model.get("reinvest") else min(available, unit))
        valid = view.live[i]
        q = held.copy()
        amounts = held * previous
        gross = np.sum(abs(amounts))
        if gross > available:
            w = amounts / gross
            automatic += 1
            cap = np.minimum(volume * 0.0025, limit * 0.25)
            targets = np.clip(w * limit, -cap, cap)
            same = (amounts * targets > 0) & (abs(targets - amounts) < model["threshold"] * limit)
            targets[same] = amounts[same]
            targets[~valid] = 0.0
            scale = min(1.0, limit / max(1.0e-9, np.sum(abs(targets))))
            unchanged = (scale >= 1.0 - 1.0e-12) & (targets == amounts)
            targets *= scale
            q = np.sign(targets) * np.floor(abs(targets) / op / view.step + 1.0e-9) * view.step
            q[(abs(q) < view.minimum) | (abs(q) * op < view.min_amount)] = 0.0
            safe = abs(held) * op <= abs(targets) * (1 + min(model["threshold"], 0.01))
            q[unchanged & safe] = held[unchanged & safe]
        if k == offset:
            assert gross <= available
            for j, fraction in zip(picks, shares, strict=True):
                if not fraction:
                    continue
                old = q[j]
                assert old > 0.0
                reduced = math.floor(old * fraction / view.step[j] + 1.0e-9) * view.step[j]
                q[j] = max(0.0, old - reduced)
                if q[j] < view.minimum[j] - view.step[j] * 1.0e-7:
                    q[j] = 0.0
        q[~valid] = 0.0
        diff = abs(q - held)
        increase = (q * held >= 0.0) & (abs(q) > abs(held))
        excluded = (diff < view.minimum - 1e-6 * view.step) | (increase & (diff * op < view.min_amount))
        q[excluded] = held[excluded]
        if np.any(abs(q - held) > view.step * 1.0e-7):
            q = reprice.assign(int(ts), view, i, limit, held, q)
        trade = (q - held) * op
        fee = estimate(abs(trade), op, volume, tick, cost) + abs(trade) * 0.002 * (~valid)
        reserve = estimate(abs(q) * close, close, volume, tick, cost)
        if reprice is not None:
            for j in np.flatnonzero(abs(trade) > 1.0e-7):
                fee[j] = reprice(
                    int(ts),
                    p.symbols[j],
                    float(q[j] - held[j]),
                    float(op[j]),
                    float(volume[j]),
                    float(fee[j]),
                    bool(valid[j]),
                )
            if i + 1 == len(p.time):
                for j in np.flatnonzero(q):
                    reserve[j] = reprice(
                        int(hi - 1),
                        p.symbols[j],
                        float(-q[j]),
                        float(close[j]),
                        float(volume[j]),
                        float(reserve[j]),
                        True,
                    )
        net = prior + q * (close - op) - fee - reserve
        capital += net.sum()
        if capital <= 0:
            raise Shortfall(f"可平仓净值耗尽 {utc(ts)}")
        assert not reprice.pending
        actual = abs(trade).sum()
        results.append(
            [
                float(net.sum()),
                float(fee.sum()),
                float(funding.sum()),
                float(actual),
                automatic,
                float(reserve.sum()),
            ]
        )
        held = q
        previous = close
    return np.asarray(results, dtype=float)
