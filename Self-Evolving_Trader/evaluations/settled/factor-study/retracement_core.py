from collections import Counter
import numpy as np
from sim.basket import utc
from sim.rate_audit import estimate
from sim.rate_fit import month_edges
from matched_fills import Shortfall, LIMIT

POLICIES = (
    "保持原计划",
    "目标空头减半",
    "退出目标空头",
    "分散到全部持仓",
    "分散到空头",
    "不要求回吐",
    "多头减半",
)


def quotes(source, left, right, view):
    assert LIMIT["entry"] <= 15
    tape = source(utc(left)[:7])
    obs = np.full(((right - left) // 3600, 2, len(view.panel.symbols)), np.nan)
    for j, name in enumerate(view.panel.symbols):
        item = tape.markets[name]
        offsets = (np.arange(left, right, 3600) - item.opening) // 60
        for k, phase in enumerate((29, 44)):
            idx = offsets + phase
            mask = (idx >= 0) & (idx < len(item.bars))
            obs[mask, k, j] = item.bars[idx[mask], 3]
    return obs


def flag(opening, held, before, marks, mode):
    side = 1 if mode == 6 else -1
    selected = np.flatnonzero(held * side > 0)
    if not len(selected):
        return None
    if not np.isfinite(marks[:, selected]).all():
        raise Shortfall("持有合约缺少30或45分钟价格")
    favorable = held[selected] * (marks[0, selected] - opening[selected])
    j = int(selected[favorable.argmax()])
    first = float(side * (marks[0, j] / opening[j] - 1))
    if first < 0.005:
        return None
    later = float(side * (marks[1, j] / opening[j] - 1))
    return j, first, later, marks[1], bool(before[j] * held[j] > 0.0)


def reduce_position(view, held, j, price, rule, active):
    fraction = 1.0 if rule == 2 else 0.5
    interest = abs(held[j]) * float(price[j]) * fraction
    result = held.copy()
    if rule == 0:
        return result, interest
    selection = np.zeros(len(held), bool)
    selection[j] = True
    if rule in (3, 4):
        selection = active & ((held != 0) if rule == 3 else (held < 0))
        amount = float(np.abs(held[selection]) @ price[selection])
        assert amount > 0 and amount >= interest - 1.0e-8
        fraction = interest / amount
    cut = np.floor(abs(held) * fraction / view.step + 1.0e-9) * view.step
    new = np.maximum(0.0, abs(held) - cut)
    new[new < view.minimum - view.step * 1.0e-7] = 0.0
    result[selection] = np.sign(held[selection]) * new[selection]
    return result, interest


def follow(view, model, begin, end, decisions, scheduled_weights, reprice, phase, balance, prices, rule):
    if type(phase) is not int or phase < 0:
        raise ValueError("月初推迟时间必须是非负整数小时")
    unit = model["capital"]
    cost = model["scenario"]["costs"]
    capital = balance
    signals = []
    positions = []
    counters = Counter()
    carry = None
    prior_held = None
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
            intervention = None
            if scheduled:
                prior_held = held.copy()
            if not scheduled and carry is not None:
                j, peak, latest, mids, legacy = carry
                decay = 0.0 < latest <= 2.0 * peak / 3.0
                apply = rule == 5 or decay
                if apply:
                    counters["信号触发"] += 1
                    if gross > available:
                        counters["风控优先"] += 1
                    elif not valid[j]:
                        counters["已退出"] += 1
                    else:
                        counters["原有仓位" if legacy else "新仓位"] += 1
                        adjustment, nominal = reduce_position(view, held, j, mids, rule, valid)
                        intervention = j, peak, latest, legacy, nominal, adjustment, decay
                        signals.append(
                            [
                                utc(ts),
                                p.symbols[j],
                                int(legacy),
                                float(held[j]),
                                peak,
                                latest,
                                1.0 - latest / peak,
                                int(decay),
                                nominal,
                            ]
                        )
                carry = None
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
            elif intervention is not None:
                q = intervention[5].copy()
            q[~valid] = 0.0
            diff = abs(q - held)
            increase = (q * held >= 0.0) & (abs(q) > abs(held))
            excluded = (diff < view.minimum - 1e-6 * view.step) | (increase & (diff * op < view.min_amount))
            q[excluded] = held[excluded]
            if np.any(abs(q - held) > view.step * 1.0e-7):
                q = reprice.assign(int(ts), view, i, limit, held, q)
            if intervention is not None:
                j = intervention[0]
                assert np.all(abs(q) <= abs(held) + view.step * 1.0e-6) and np.all(q * held >= -1.0e-7)
                delta = abs(q - held) * op * valid
                positions.append(
                    [utc(ts), p.symbols[j], float(delta.sum()), float(delta[j]), int(intervention[3])]
                )
            if scheduled and k + 1 < len(scheduled_weights):
                counters["有效观察"] += 1
                carry = flag(p.open[i], q, prior_held, prices[k], rule)
                if carry is not None:
                    counters["收益达标"] += 1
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
    return rows, trades, contributions, signals, positions, counters
