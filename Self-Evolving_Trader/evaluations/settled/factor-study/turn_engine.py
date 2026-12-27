import numpy as np
from sim.basket import utc
from sim.rate_fit import month_edges
from sim.rate_audit import estimate
from matched_fills import Shortfall

from dataclasses import dataclass


@dataclass(frozen=True)
class Turn:
    names: np.ndarray
    price_only: np.ndarray
    breadth: np.ndarray
    volume: np.ndarray
    lag: int


def rules(view, n, lag):
    p = view.panel
    px = p.close
    ix = np.arange(n, len(p.time)) - lag - 1
    assert np.array_equal(p.time[ix] + (lag + 1) * 3600, p.time[n:])
    opened = ix - 6
    all_days = np.lib.stride_tricks.sliding_window_view(view.live, 7, axis=0)[opened].all(-1)
    observed = np.lib.stride_tricks.sliding_window_view(
        (p.volume > 0) & (p.buy >= 0) & (p.buy <= p.volume), 6, axis=0
    )[opened + 1].all(-1)
    enough = np.all(all_days & observed, axis=1)
    assert px.shape[1] == 20
    up = px[ix] > px[ix - 1]
    longer = px[ix] > px[opened]
    net = 2 * p.buy - p.volume
    current = net[ix] > 0
    previous = np.lib.stride_tricks.sliding_window_view(net, 6, axis=0)[opened + 1].sum(-1) < 0
    b = up.sum(1)
    u = current.sum(1)
    baseline = enough & (b >= 12) & (longer.sum(1) <= 8)
    event = baseline & (u >= 12) & (previous.sum(1) >= 12)
    return Turn((up & current & previous) & event[:, None], up & baseline[:, None], b, u, lag)


def revise(view, mode, mask, held, px):
    active = (held < 0) & mask
    assert active.any() and mode in range(6)
    gross = np.maximum(-held, 0.0) * px
    target = gross[active].sum() * (1.0 if mode == 3 else 0.5)
    if mode == 0:
        return held.copy(), target
    ratio = (
        np.where(active, 1.0 if mode == 3 else 0.5, 0.0)
        if mode != 2
        else np.where(held < 0, target / gross.sum(), 0.0)
    )
    size = np.floor(abs(held) * ratio / view.step + 1.0e-8) * view.step
    size[size + 1.0e-10 < view.minimum] = 0.0
    result = held + size
    result[(held < 0) & (size > 0) & (-result < view.minimum)] = 0.0
    assert (result >= held - 1.0e-8).all() and np.all(abs(result) <= abs(held) + 1.0e-7)
    return result, target


def run_path(view, model, begin, end, decisions, scheduled_weights, reprice, phase, balance, tests, mode):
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
    observed = []
    triggered = False
    assert tests.lag == model["lag_hours"] and 0 <= phase < 6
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
            slot = (k - phase) % 6
            if not slot:
                triggered = False
            test = (
                k > phase
                and (slot == 5 if mode != 5 else (slot > 0 and not triggered))
                and k + 6 - slot < len(scheduled_weights)
            )
            changed = False
            if test and not scheduled and gross <= available:
                selection = (tests.price_only if mode == 4 else tests.names)[k]
                if np.any((held < 0) & selection):
                    q, asked = revise(view, mode, selection, held, op)
                    changed = True
                    triggered = True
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
            if changed:
                actual = float(abs(trade).sum())
                selected = ",".join(p.symbols[j] for j in np.flatnonzero((held < 0) & selection))
                observed.append(
                    [
                        int(ts),
                        slot,
                        selected,
                        float(asked),
                        actual,
                        float(held @ op),
                        float(q @ op),
                        int(tests.breadth[k]),
                        int(tests.volume[k]),
                    ]
                )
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
    return rows, trades, contributions, position, pnl_coin, observed
