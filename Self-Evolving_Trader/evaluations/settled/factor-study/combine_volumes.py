from __future__ import annotations
from collections import defaultdict
import math
import numpy as np
from matched_fills import LIMIT, Shortfall
from reserved_factors import Windowed
from sim.basket import utc
from sim.volume_allocation import match_volume


class Captured(Windowed):
    def __init__(self, delay, settings, quote):
        super().__init__(delay, settings, quote)
        self.used = defaultdict(float)
        self.ceiling = {}
        self.totals = defaultdict(float)

    def update(self, s, ts, quantity, amount):
        sign = int(quantity > 0)
        tag = (s, ts, sign)
        limit = amount * LIMIT["participation"]
        self.used[tag] += abs(quantity)
        self.ceiling[tag] = limit
        self.totals[s, ts // 3600] += quantity
        assert self.used[tag] <= limit + 1.0e-6

    def __call__(self, t, sym, delta, base, volume, estimate_cost, active):
        charge = super().__call__(t, sym, delta, base, volume, estimate_cost, active)
        if not active or t % 3600 != 3599:
            return charge
        table = self.quotes(utc(t)[:7]).markets[sym]
        side = int(delta > 0)
        tick = float(self.steps[sym])
        remain = round(abs(delta) / tick)
        for stamp in range(t + 1 - 42 * 60, t + 1, 60):
            n = (stamp - table.opening) // 60
            quantity = float(table.quantity[n, side])
            take = min(remain, math.floor(quantity * LIMIT["participation"] / tick + 1.0e-9))
            if take:
                self.update(sym, stamp, math.copysign(take * tick, delta), quantity)
            remain -= take
            if not remain:
                break
        assert not remain
        return charge

    def assign(self, t, view, index, budget, held, goal):
        self.steps = dict(zip(view.panel.symbols, view.step, strict=True))
        series = self.quotes(utc(t)[:7])
        duration = min(LIMIT["entry"], (self.ends[utc(t)[:7]] - int(t) - 42 * 60 - self.lag) // 60)
        assert 1 <= duration <= LIMIT["entry"]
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
                for spot in np.flatnonzero(path[j]):
                    self.update(
                        names[j],
                        int(t) + self.lag + 60 * int(spot),
                        path[j, spot] * view.step[j],
                        qty[j, spot, int(turnover > 0)],
                    )
                self.pending[names[j]] = mean[j], int(t) + self.lag + 60 * (int(offset[j]) + 1) - 1
        return fills


def common(a, b):
    overlap = 0
    bad = 0
    for key in a.used.keys() & b.used.keys():
        assert a.ceiling[key] == b.ceiling[key]
        overlap += 1
        bad += int(a.used[key] + b.used[key] > a.ceiling[key] + 1.0e-6)
    return overlap, bad
