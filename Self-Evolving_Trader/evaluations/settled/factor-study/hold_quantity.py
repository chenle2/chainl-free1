import numpy as np
from sim.basket import utc
from sim.rate_audit import estimate
from sim.rate_fit import month_edges
from matched_fills import Shortfall

RULES = (
    "不动",
    "续仓减半",
    "新仓和续仓都减半",
    "仅新仓减半",
    "续仓全退",
    "续仓减半六小时后恢复",
    "续仓减半十小时后恢复",
)


def simulate(view, model, begin, end, decisions, scheduled_weights, reprice, phase, balance, proposals, rule):
    if type(phase) is not int or phase < 0:
        raise ValueError("月初推迟时间必须是非负整数小时")
    unit = model["capital"]
    cost = model["scenario"]["costs"]
    capital = balance
    activities = []
    initial = None
    gain = None
    pending = {}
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
            detail = None
            if scheduled:
                initial = held.copy()
                pending.clear()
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
            elif k in proposals and rule:
                target, other = proposals[k]
                old = initial[target] > 0
                branch = (old and rule in (1, 2, 4, 5, 6)) or (not old and rule in (2, 3))
                eligible = held[target] > 0 and held[other] > 0 and valid[target] and valid[other]
                if branch and eligible and gain[target] < 0:
                    share = 1.0 if rule == 4 else 0.5
                    units = np.floor(held[target] * share / view.step[target] + 1.0e-9) * view.step[target]
                    q[target] = max(0.0, held[target] - units)
                    if q[target] < view.minimum[target] - view.step[target] * 1.0e-7:
                        q[target] = 0.0
                    detail = target, "减仓", old
            elif k in pending:
                target, quantity = pending[k]
                if held[target] > 0 and held[target] < quantity and valid[target]:
                    total = max(0.0, limit - abs(held * op).sum() + held[target] * op[target])
                    allowed = min(total, limit * 0.25, volume[target] * 0.0025, quantity * op[target])
                    desired = np.floor(allowed / op[target] / view.step[target] + 1.0e-9) * view.step[target]
                    q[target] = max(held[target], min(quantity, desired))
                    detail = target, "恢复", True
            q[~valid] = 0.0
            diff = abs(q - held)
            increase = (q * held >= 0.0) & (abs(q) > abs(held))
            excluded = (diff < view.minimum - 1e-6 * view.step) | (increase & (diff * op < view.min_amount))
            q[excluded] = held[excluded]
            if np.any(abs(q - held) > view.step * 1.0e-7):
                q = reprice.assign(int(ts), view, i, limit, held, q)
            if detail is not None:
                symbol, action, last = detail
                delta = q[symbol] - held[symbol]
                if action == "减仓":
                    assert delta <= 1.0e-9 and q[symbol] >= 0.0
                    if rule in (5, 6) and delta < -1.0e-9:
                        horizon = 6 if rule == 5 else 10
                        pending[k + horizon] = (symbol, held[symbol])
                else:
                    assert delta >= -1.0e-9
                    if delta > 1.0e-9:
                        assert (
                            abs(q * op).sum() <= limit + 1.0e-6
                            and q[symbol] * op[symbol] <= limit * 0.25 + 1.0e-6
                        )
                activities.append(
                    [
                        utc(ts),
                        p.symbols[symbol],
                        action,
                        int(last),
                        held[symbol],
                        q[symbol],
                        op[symbol],
                        delta * op[symbol],
                    ]
                )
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
                gain = net.copy()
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
    return rows, trades, contributions, activities
