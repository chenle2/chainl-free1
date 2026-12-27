from __future__ import annotations
from collections import Counter
import math
import numpy as np
from sim.volume_allocation import match_volume
from sim.volume_prices import execution_window
from sim.depth_cost import execution_cost
from sim.rate_audit import estimate
from sim.liquid_panel import liquid_market
from sim.rate_fit import month_edges
from sim.regime_observation import digest
from sim.group_ledger import read
from sim.basket import utc
from minute_table import OUT, month_table

LIMIT = read(OUT / "partial-plan.json")
assert digest(OUT / "partial-plan.json") == "ef2074556bf721a75d6f51dcf46d32249e1c30533e4eda3beb9bbce350b5ad3b"


class Shortfall(Exception):
    pass


class Bounded:
    def __init__(self, lag, settings):
        self.lag = lag
        self.costs = settings
        self.records = []
        self.messages = []
        self.tally = Counter()
        self.pending = {}

    def assign(self, t, view, index, budget, held, goal):
        series = month_table(utc(t)[:7])
        duration = LIMIT["entry"]
        fraction = LIMIT["participation"]
        names = view.panel.symbols
        shape = len(names), duration
        opening = np.ones(shape)
        qty = np.zeros((*shape, 2))
        amount = np.zeros_like(qty)
        prior = np.where(view.live[index], held, 0.0)
        assert (abs(goal[~view.live[index]]) < 1e-10).all()
        for j, coin in enumerate(names):
            if prior[j] == goal[j] == 0:
                continue
            item = series.markets[coin]
            first = (int(t) + self.lag - item.opening) // 60
            if first < 0 or first + duration > len(item.bars):
                raise Shortfall(f"{utc(t)} {coin} 缺分钟报价")
            cut = slice(first, first + duration)
            opening[j] = item.bars[cut, 0]
            qty[j] = item.quantity[cut]
            amount[j] = item.value[cut]
        fills, mean, offset, path, blocked = match_volume(
            prior,
            goal,
            view.step,
            view.minimum,
            view.min_amount,
            float(budget),
            0.25,
            fraction,
            opening,
            qty,
            amount,
        )
        fills = np.where(abs(fills - prior) < view.step * 1e-7, prior, fills)
        self.pending = {}
        for j in np.flatnonzero(abs(goal - prior) > view.step * 1.0e-7):
            requested = goal[j] - prior[j]
            turnover = fills[j] - prior[j]
            assert requested * turnover >= -1e-9 and abs(turnover) <= abs(requested) + 1.0e-6
            self.tally["requested"] += 1
            if abs(goal[j] - fills[j]) > 1e-6 * view.step[j]:
                reason = "部分" if offset[j] >= 0 else "未成交"
                self.tally[reason] += 1
                self.messages.append(
                    [
                        utc(t),
                        names[j],
                        prior[j],
                        goal[j],
                        fills[j],
                        turnover,
                        view.panel.open[index, j],
                        reason,
                        int(blocked[j]),
                    ]
                )
            if offset[j] >= 0:
                assert abs(path[j].sum() * view.step[j] - turnover) < 1e-6
                self.pending[names[j]] = mean[j], int(t) + self.lag + 60 * (int(offset[j]) + 1) - 1
        return fills

    def __call__(self, t, sym, delta, base, volume, estimate_cost, active):
        if not active:
            self.tally["expired"] += 1
            self.records.append([utc(t), sym, delta, base, "expired", None, None, estimate_cost])
            return estimate_cost
        if t % 3600 == 3599:
            data = month_table(utc(t)[:7]).markets[sym]
            result = execution_window(
                data, delta, t, self.lag, LIMIT["participation"], LIMIT["entry"], LIMIT["terminal"]
            )
            if result is None:
                raise Shortfall(f"月末可用量不足 {utc(t)} {sym} {delta}")
            actual, seen, kind = result
        else:
            actual, seen = self.pending.pop(sym)
            assert t + self.lag <= seen < t + self.lag + LIMIT["entry"] * 60
            kind = "minute" if seen - t - self.lag < 60 else "extended"
        assert actual > 0 and math.isfinite(actual)
        self.tally[kind] += 1
        cost = execution_cost(delta, base, actual, volume, self.costs["slippage"], self.costs["commission"])
        self.records.append([utc(t), sym, delta, base, kind, utc(seen), actual, cost])
        return cost


class ExtraClosing:
    def get(self, t, symbol, quantity, lag):
        rows = month_table(utc(t)[:7]).markets[symbol]
        return execution_window(
            rows, quantity, t, lag, LIMIT["participation"], LIMIT["entry"], LIMIT["terminal"]
        )


def trace_matched(root, model, begin, end, strategy, reprice, phase):
    if type(phase) is not int or phase < 0:
        raise ValueError("月初推迟时间必须是非负整数小时")
    unit = model["capital"]
    cost = model["scenario"]["costs"]
    capital = unit
    rows = []
    trades = []
    contributions = {}
    for lo, hi in month_edges(begin, end):
        source = root[int(utc(lo)[:4])] if isinstance(root, dict) else root
        view = liquid_market(source, lo, hi, len(model["spec"]["symbols"]))
        p = view.panel
        before = 40 * 24
        if before + phase >= len(p.time):
            raise ValueError("首笔交易已超过月度评估区间")
        decisions, interval = strategy(view, before + phase)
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
            scheduled = k >= phase and (k - phase) % interval == 0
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
    return rows, trades, contributions
