import numpy as np
from sim.basket import utc
from sim.rate_fit import month_edges
from sim.rate_audit import estimate
from matched_fills import Shortfall

LABELS = (
    "市场方向",
    "选币",
    "仓位分配",
    "交易成本影响",
    "资金费影响",
    "预计退出成本影响",
    "净收益",
    "等权市场收益",
    "开盘后净持仓",
    "开盘后总持仓",
    "最大单币占比",
    "初始目标净仓位",
    "有无调仓计划",
    "收盘后总持仓",
)


def components(weight, gains, valid):
    assert valid.sum(1).min() > 0
    market = (gains * valid).sum(1) / valid.sum(1)
    direction = weight.sum(1) * market
    raw = (weight * gains).sum(1)
    equal = np.zeros(len(raw))
    for sign in (1, -1):
        mask = weight * sign > 1.0e-8
        equal += (weight * mask).sum(1) * (gains * mask).sum(1) / np.maximum(1, mask.sum(1))
    return np.column_stack((direction, equal - direction, raw - equal))


def decompose(view, position, ledger, signals, schedule):
    p = view.panel
    first = 960
    old = np.vstack((np.zeros(position.shape[1]), position[:-1]))
    previous = p.close[first - 1 : -1]
    opening = p.open[first:]
    close = p.close[first:]
    before = components(old * previous, opening / previous - 1, view.live[first:] & view.live[first - 1 : -1])
    now = components(position * opening, close / opening - 1, view.live[first:])
    fees = np.array([r[4] for r in ledger])
    paid = np.array([r[5] for r in ledger])
    reserve = np.array([r[6] for r in ledger])
    movement = np.diff(np.r_[0.0, reserve])
    gain = np.array([r[1] for r in ledger])
    benchmark = (close / previous - 1) * (view.live[first:] & view.live[first - 1 : -1])
    eligible = (view.live[first:] & view.live[first - 1 : -1]).sum(1)
    exposure = position * opening
    net = exposure.sum(1)
    gross = abs(exposure).sum(1)
    maximum = abs(exposure).max(1) / np.maximum(1.0e-9, gross)
    target = signals[first - 2 : -2].sum(1)
    target[~schedule] = 0.0
    after = np.array([r[3] for r in ledger])
    array = np.column_stack(
        (
            before + now,
            -fees,
            -paid,
            -movement,
            gain,
            benchmark.sum(1) / eligible,
            net,
            gross,
            maximum,
            target,
            schedule.astype(float),
            after,
        )
    )
    assert array.shape == (len(ledger), len(LABELS)) and np.isfinite(array).all()
    np.testing.assert_allclose(array[:, :6].sum(1), gain, atol=1.0e-6, rtol=0)
    np.testing.assert_allclose(paid, (old * p.funding[first:]).sum(1), atol=1.0e-7, rtol=0)
    return array


def tracked(view, model, begin, end, decisions, scheduled_weights, reprice, phase, balance):
    if type(phase) is not int or phase < 0:
        raise ValueError("月初推迟时间必须是非负整数小时")
    unit = model["capital"]
    cost = model["scenario"]["costs"]
    capital = balance
    position = np.zeros((len(view.panel.time) - 960, len(view.panel.symbols)))
    pnl_coin = np.zeros_like(position)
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
            position[k] = q
            pnl_coin[k] = net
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
    return rows, trades, contributions, position, pnl_coin
