from __future__ import annotations
from functools import lru_cache
from dataclasses import replace
import math
import numpy as np
from numba import njit
from sim.basket import utc
from sim.volume_allocation import match_volume
from reserved_factors import Windowed
from matched_fills import LIMIT, Shortfall
from normalized_2022 import prices, SYMBOL, EVENT

CLOCK = EVENT // 3600 * 3600


def delivery(view, amount):
    p = view.panel
    if SYMBOL not in p.symbols or not p.time[960] <= CLOCK <= p.time[-1]:
        return view
    j = p.symbols.index(SYMBOL)
    i = int(p.time.searchsorted(CLOCK))
    assert p.time[i] == CLOCK and view.live[i, j] and not view.live[i + 1, j]
    active = view.live.copy()
    active[i:, j] = False
    fields = {}
    for key in ("open", "high", "low", "close"):
        updated = getattr(p, key).copy()
        updated[i:, j] = amount
        fields[key] = updated
    return replace(view, live=active, panel=replace(p, **fields))


@lru_cache(maxsize=12)
def edges(key):
    table = prices(key)
    return {s: row.bars[:, 1:3] for s, row in table.markets.items()}


class Movements(Windowed):
    def __init__(self, delay, costs):
        super().__init__(delay, costs, prices)
        self.fees_at = {}
        self.actions = []
        self.delivered = []

    def start(self, view, start, end):
        assert not self.fees_at and not self.pending
        self.actions = []
        self.ends = {utc(start)[:7]: end}
        self.steps = dict(zip(view.panel.symbols, view.step, strict=True))
        self.begin = start
        self.stop = end
        self.changes = np.zeros(((end - start) // 60, len(view.panel.symbols)))
        self.debits = np.zeros_like(self.changes)
        self.order = {s: j for j, s in enumerate(view.panel.symbols)}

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
                use = np.flatnonzero(path[j])
                part = path[j, use] * view.step[j]
                assert (part * turnover > 0).all()
                side = int(turnover > 0)
                prices = amount[j, use, side] / qty[j, use, side]
                self.fees_at[names[j]] = (int(t) + self.lag + 60 * use, part, prices)
                self.pending[names[j]] = mean[j], int(t) + self.lag + 60 * (int(offset[j]) + 1) - 1
        return fills

    def final_orders(self, sym, quantity):
        record = prices(utc(self.begin)[:7]).markets[sym]
        lots = self.steps[sym]
        first = self.stop - 42 * 60
        i = (first - record.opening) // 60
        side = int(quantity > 0)
        q = record.quantity[i : i + 42, side]
        v = record.value[i : i + 42, side]
        capacity = np.floor(q * LIMIT["participation"] / lots + 1.0e-9)
        size = round(abs(quantity) / lots)
        steps = np.diff(np.r_[0.0, np.minimum(capacity.cumsum(), size)])
        assert abs(steps.sum() - size) < 1.0e-6
        used = np.flatnonzero(steps)
        return first + used * 60, np.sign(quantity) * steps[used] * lots, v[used] / q[used]

    def __call__(self, t, sym, delta, base, volume, estimate_cost, active):
        cost = super().__call__(t, sym, delta, base, volume, estimate_cost, active)
        if not active:
            assert t == CLOCK and sym == SYMBOL and self.begin <= EVENT < self.stop
            stamps, units, values = np.array([EVENT]), np.array([delta]), np.array([delta * base + cost])
            self.delivered.append([utc(EVENT), sym, -delta, base, cost])
        else:
            stamps, units, levels = (
                self.final_orders(sym, delta) if t % 3600 == 3599 else self.fees_at.pop(sym)
            )
            impact = self.costs["slippage"] * (1 + math.sqrt(abs(delta) * base / max(1.0, volume * 0.001)))
            signed = math.copysign(1.0, delta)
            values = (
                units
                * levels
                * (1 + signed * impact / 10000.0)
                * (1 + signed * self.costs["commission"] / 10000.0)
            )
        assert math.isclose(float(units.sum()), delta, rel_tol=1.0e-9, abs_tol=1.0e-7)
        assert math.isclose(float(values.sum()), delta * base + cost, rel_tol=1.0e-11, abs_tol=1.0e-6)
        at = (stamps - self.begin) // 60
        j = self.order[sym]
        assert np.all((stamps >= self.begin) & (stamps < self.stop)) and len(set(at)) == len(stamps)
        assert (self.changes[at, j] == 0).all()
        self.changes[at, j] = units
        self.debits[at, j] = values
        self.actions.append((sym, len(stamps), float(cost)))
        return cost


@njit(cache=True)
def bounds(capital, low, high, flows, amounts, paid):
    intervals, assets = flows.shape
    previous = np.zeros(assets)
    gross_limit = 0.0
    lowest = capital
    lowest_at = 0
    highest = capital
    maximum_drop = 0.0
    draw_at = 0
    missing = -1
    floor = 0.0
    ratio_at = 0
    balance = capital
    trace = np.empty(intervals // 60)
    positions = np.empty((intervals // 60, assets))
    for i in range(intervals):
        h = i // 60
        if i % 60 == 0:
            balance -= max(0.0, paid[h])
        lower = balance
        upper = balance
        nominal = 0.0
        movement = 0.0
        for j in range(assets):
            old = previous[j]
            value = flows[i, j]
            if abs(old) < 1.0e-10 and value == 0.0:
                continue
            after = old + value
            cost = amounts[i, j]
            opening_floor = old * (low[i, j] if old > 0 else high[i, j])
            closing_floor = after * (low[i, j] if after > 0 else high[i, j]) - cost
            opening_high = old * (high[i, j] if old > 0 else low[i, j])
            closing_high = after * (high[i, j] if after > 0 else low[i, j]) - cost
            lower += min(opening_floor, closing_floor)
            upper += max(opening_high, closing_high)
            nominal += max(abs(after), abs(old)) * high[i, j]
            movement += cost
            previous[j] = after
        balance -= movement
        assert lower <= upper + 1.0e-5
        if lower <= 0.0 and missing < 0:
            missing = i
        if lower < lowest:
            lowest = lower
            lowest_at = i
        highest = max(upper, highest)
        draw = 100.0 * (1.0 - lower / highest)
        if draw > maximum_drop:
            draw_at = i
            maximum_drop = draw
        gross_limit = max(gross_limit, nominal)
        if nominal > 0:
            rate = nominal / max(1.0e-9, lower)
            if rate > floor:
                floor = rate
                ratio_at = i
        if i % 60 == 59:
            balance -= min(0.0, paid[h])
            trace[h] = balance
            positions[h] = previous
    return trace, positions, lowest, lowest_at, maximum_drop, draw_at, missing, gross_limit, floor, ratio_at


@lru_cache(maxsize=13)
def price_window(symbols, first, last, settlement):
    times = (last - first) // 60
    low = np.full((times, len(symbols)), np.nan, dtype=float)
    high = np.full_like(low, np.nan)
    raw = edges(utc(first)[:7])
    for j, s in enumerate(symbols):
        bars = raw[s]
        n = len(bars)
        if n < times:
            assert s == SYMBOL and first + n * 60 == EVENT
            low[n:, j] = settlement
            high[n:, j] = settlement
        low[:n, j] = bars[:, 1]
        high[:n, j] = bars[:, 0]
    assert np.isfinite(low).all() and np.isfinite(high).all() and np.all((low > 0) & (high >= low))
    return low, high


def assess(view, initial, venue, records, held, settlement):
    p = view.panel
    assert not venue.fees_at and not venue.pending
    cash_audit = np.asarray([r[1:] for r in records])
    low, high = price_window(tuple(p.symbols), venue.begin, venue.stop, settlement)
    pnl = cash_audit[:, 0]
    paid = cash_audit[:, 4]
    cash, positions, worst, at, draw, high_at, gap, gross, ratio, focus = bounds(
        initial, low, high, venue.changes, venue.debits, paid
    )
    assert np.isfinite(cash).all()
    np.testing.assert_allclose(positions[:-1], held[:-1], atol=2.0e-6, rtol=1.0e-12)
    np.testing.assert_allclose(positions[-1], np.zeros(positions.shape[1]), rtol=0.0, atol=2.0e-6)
    marks = (p.close[960:] * positions).sum(axis=1)
    reserve = cash_audit[:, 5].copy()
    reserve[-1] = 0.0
    independent = cash + marks - reserve
    np.testing.assert_allclose(independent, initial + pnl.cumsum(), rtol=0.0, atol=1.0e-5)
    diff = float(abs(independent - cash_audit[:, 1]).max())
    assert diff < 1.0e-5
    return [
        utc(venue.begin)[:7],
        float(worst),
        utc(venue.begin + at * 60),
        float(draw),
        utc(venue.begin + high_at * 60),
        utc(venue.begin + gap * 60) if gap >= 0 else "",
        float(gross),
        float(ratio),
        utc(venue.begin + focus * 60),
        diff,
        int(np.count_nonzero(venue.changes)),
    ]
