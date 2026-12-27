import numpy as np
from sim.basket import utc
from sim.rate_audit import estimate
from sim.rate_fit import month_edges
from matched_fills import Shortfall

RULES = (
    "固定本金上限",
    "利润投入一半",
    "利润投入四分之一",
    "利润投入四分之三",
    "全额复投",
    "本金上限125%",
    "本金上限150%",
    "波动率调整",
    "波动率比值平方",
    "回撤调整",
)


def multiplier(view, first):
    panel = view.panel
    valid = view.live[1:] & view.live[:-1]
    movement = np.where(valid, panel.close[1:] / panel.close[:-1] - 1.0, np.nan)
    daily = np.nanmean(movement, axis=1)
    times = np.arange(first, len(panel.time))

    def risk(steps):
        end = times - 2
        squares = np.r_[0.0, np.cumsum(daily * daily)]
        return np.sqrt(np.maximum(0.0, (squares[end] - squares[end - steps]) / steps))

    out = np.minimum(1.0, risk(168) / np.maximum(1.0e-8, risk(24)))
    assert np.isfinite(out).all() and (out >= 0).all()
    for i in (0, 24, len(times) - 1):
        t = times[i] - 2
        end = np.sqrt(np.mean(daily[t - 24 : t] ** 2))
        ref = np.sqrt(np.mean(daily[t - 168 : t] ** 2))
        assert abs(out[i] - min(1.0, ref / max(1.0e-8, end))) < 1.0e-7
    return out


def budget(unit, capital, peak, policy, retained):
    if policy == 0 or capital <= unit:
        return 0.98 * min(unit, capital)
    if policy == 4:
        return 0.98 * capital
    if policy in (5, 6):
        return 0.98 * min(capital, unit * (1.25 if policy == 5 else 1.5))
    if policy in (7, 8):
        share = retained if policy == 7 else retained**2
    elif policy == 9:
        share = min(1.0, max(0.0, 1.0 - (1.0 - capital / peak) / 0.1))
    else:
        share = {1: 0.5, 2: 0.25, 3: 0.75}[policy]
    return 0.98 * (unit + (capital - unit) * share)


def replay(
    view, model, begin, end, decisions, scheduled_weights, reprice, phase, balance, peak, policy, retained
):
    if type(phase) is not int or phase < 0:
        raise ValueError("月初推迟时间必须是非负整数小时")
    unit = model["capital"]
    cost = model["scenario"]["costs"]
    capital = balance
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
            limit = budget(unit, available, peak, policy, retained[k])
            assert 0.0 < limit <= available * 0.98 + 1.0e-7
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
            capital += net.sum()
            peak = max(peak, capital)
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
    return rows, trades, contributions, peak
