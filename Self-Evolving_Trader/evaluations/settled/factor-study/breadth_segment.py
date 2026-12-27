import numpy as np
from sim.basket import utc
from sim.rate_fit import month_edges
from sim.rate_audit import estimate
from matched_fills import Shortfall


from breadth_review import decide


def action(view, i, held, mode):
    p = view.panel
    q = dict(zip(p.symbols, held.tolist(), strict=True))
    px = dict(zip(p.symbols, p.open[i - 1].tolist(), strict=True))
    rules = {
        s: dict(step=step, minimum=minimum)
        for s, step, minimum in zip(p.symbols, view.step, view.minimum, strict=True)
    }
    selection = decide(q, px, rules, True, 0.5)
    target = selection["plans"][mode]
    new = np.array([target.get(s, q[s]) for s in p.symbols])
    assert (abs(new) <= abs(held) + view.step * 1e-7).all() and (new * held >= -1e-8).all()
    return new, selection["active"]


def path(
    view,
    model,
    begin,
    end,
    decisions,
    scheduled_weights,
    reprice,
    balance,
    start,
    stop,
    prior_units,
    prior_reserve,
    actions,
):
    if not 0 <= start < stop <= len(scheduled_weights):
        raise ValueError("回放小时范围有误")
    unit = model["capital"]
    cost = model["scenario"]["costs"]
    capital = balance
    position = np.zeros((stop - start, len(view.panel.symbols)))
    changes = []
    pnl_coin = np.zeros_like(position)
    rows = []
    trades = []
    contributions = {}
    orders = np.zeros(17, dtype=float)
    for lo, hi in month_edges(begin, end):
        assert (lo, hi) == (begin, end)
        p = view.panel
        before = 40 * 24

        assert len(scheduled_weights) == len(p.time) - before and decisions.shape == p.close.shape
        increments = np.broadcast_to(p.ticks, p.open.shape)
        previous = p.close[before + start - 1]
        held = prior_units.copy()
        reserve = prior_reserve.copy()
        for k in range(start, stop):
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
            scheduled = bool(scheduled_weights[k])
            rebalance = scheduled or gross > available
            if rebalance:
                orders[0] += 1
                orders[1] += int(not scheduled)
                orders[2] += int(available < unit - 1.0e-7)
                w = decisions[cutoff] if scheduled else amounts / gross
                cap = np.minimum(volume * 0.0025, limit * 0.25)
                targets = np.clip(w * limit, -cap, cap)
                orders[3] += float(abs(w * limit).sum())
                orders[4] += float(abs(targets).sum())
                same = (amounts * targets > 0) & (abs(targets - amounts) < model["threshold"] * limit)
                targets[same] = amounts[same]
                targets[~valid] = 0.0
                scale = min(1.0, limit / max(1.0e-9, np.sum(abs(targets))))
                unchanged = (scale >= 1.0 - 1.0e-12) & (targets == amounts)
                targets *= scale
                q = np.sign(targets) * np.floor(abs(targets) / op / view.step + 1.0e-9) * view.step
                zero = (abs(q) < view.minimum) | (abs(q) * op < view.min_amount)
                intended = (abs(targets) > 1.0e-8) & valid
                orders[5] += int(intended.sum())
                orders[6] += int((zero & intended).sum())
                orders[7] += float(abs(targets[zero & intended]).sum())
                orders[8] += float(abs(q[~zero] * op[~zero] - targets[~zero]).sum())
                q[zero] = 0.0
                safe = abs(held) * op <= abs(targets) * (1 + min(model["threshold"], 0.01))
                q[unchanged & safe] = held[unchanged & safe]
            chosen = actions.get(k)
            if chosen is not None:
                assert not scheduled and 1 <= chosen <= 4
                proposed, applied = action(view, i, held, chosen)
                if not rebalance and applied:
                    q = proposed.copy()
            q[~valid] = 0.0
            diff = abs(q - held)
            increase = (q * held >= 0.0) & (abs(q) > abs(held))
            excluded = (diff < view.minimum - 1e-6 * view.step) | (increase & (diff * op < view.min_amount))
            if rebalance:
                blocked = excluded & (diff > view.step * 1.0e-7)
                orders[9] += int(blocked.sum())
                orders[10] += float((diff[blocked] * op[blocked]).sum())
            q[excluded] = held[excluded]
            if np.any(abs(q - held) > view.step * 1.0e-7):
                q = reprice.assign(int(ts), view, i, limit, held, q)
            if chosen is not None:
                requested = float(abs(proposed - held) @ op)
                done = float(abs(q - held) @ op)
                changes.append(
                    (
                        int(ts),
                        chosen,
                        int(applied),
                        int(rebalance),
                        requested,
                        done,
                        int((abs(q - held) > view.step * 1e-7).sum()),
                    )
                )
            if rebalance:
                orders[11] += float(abs(q * op - targets).sum())
                orders[12] += float(abs((q * op - targets).sum()))
                orders[13] += float(abs(targets).sum())
                orders[14] += float(abs(q * op).sum())
            orders[15] = max(float(orders[15]), float((abs(q) * op).sum() / available))
            orders[16] += int((abs(q) * op).sum() > available + 1e-6)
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
            position[k - start] = q
            pnl_coin[k - start] = net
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
        if stop < len(scheduled_weights):
            continue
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
    return rows, trades, contributions, position, pnl_coin, orders, changes
