from __future__ import annotations
import numpy as np
from sim.basket import utc
from sim.rate_fit import month_edges
from sim.rate_audit import estimate
from matched_fills import Shortfall

MODES = (
    "保持原分配",
    "两侧调整四分之一",
    "只调整多头",
    "只调整空头",
    "两侧调整八分之一",
    "两侧调整一半",
    "颠倒持仓排名",
    "仅在现有持仓中调整",
)


def allocate_side(value, ceiling, pool, fraction):
    total = value.sum()
    if total < 1.0e-8 or not np.any(pool):
        return value, 0.0
    held = value[pool].sum()
    capacity = np.maximum(ceiling[pool] - value[pool], 0.0).sum()
    margin = total - held
    allowed = fraction if margin < 1.0e-8 else min(fraction, capacity / margin)
    if allowed < 1.0e-10:
        return value, 0.0
    amount = allowed * total
    result = value * (1.0 - allowed)
    eligible = np.flatnonzero(pool)
    space = np.maximum(0.0, ceiling[pool] - result[pool])
    order = np.argsort(space, kind="stable")
    for slot, j in enumerate(order):
        each = amount / (len(order) - slot)
        if space[j] + 1.0e-12 >= each:
            result[eligible[order[slot:]]] += each
            amount = 0.0
            break
        result[eligible[j]] += space[j]
        amount -= space[j]
    assert abs(amount) < 1.0e-6
    assert abs(total - result.sum()) < 1.0e-6 and np.max(result - ceiling) < 1.0e-6
    return result, allowed


def distribute(initial, rank, limit, active, variant):
    share = {4: 0.125, 5: 0.5}.get(variant, 0.25)
    assert variant in range(1, len(MODES))
    indicator = -rank if variant == 6 else rank
    output = np.zeros_like(initial)
    details = []
    for direction in (1.0, -1.0):
        value = np.maximum(0.0, initial * direction)
        eligible = (direction * indicator > 0.0) & (direction * initial >= 0.0) & active & (limit > 0.0)
        if variant == 7:
            eligible &= value > 0.0
        modify = not ((variant == 2 and direction < 0.0) or (variant == 3 and direction > 0.0))
        new, proportion = allocate_side(value, limit, eligible, share) if modify else (value, 0.0)
        output += direction * new
        details.extend([value.sum(), new.sum() - value.sum(), proportion, 0.5 * abs(new - value).sum()])
    assert (
        abs(output.sum() - initial.sum()) <= 1.0e-6 and abs(abs(output).sum() - abs(initial).sum()) <= 1.0e-6
    )
    assert (initial * output >= -1.0e-8).all() and np.max(abs(output) - limit) <= 1.0e-6
    return output, details


def directed(
    view, model, begin, end, decisions, scheduled_weights, reprice, phase, balance, names, seen, variant
):
    if type(phase) is not int or phase < 0:
        raise ValueError("月初推迟时间必须是非负整数小时")
    unit = model["capital"]
    cost = model["scenario"]["costs"]
    capital = balance
    diagnostics = []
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
                if scheduled and variant and seen[k]:
                    targets, adjustment = distribute(targets, names[k], cap, view.live[cutoff], variant)
                    diagnostics.append(adjustment)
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
    return rows, trades, contributions, position, pnl_coin, diagnostics
