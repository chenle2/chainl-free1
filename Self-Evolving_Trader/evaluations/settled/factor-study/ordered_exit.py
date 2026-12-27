from __future__ import annotations
import math
from sim.scheduled_exit import scheduled_exit
from sim.basket import utc
from sim.depth_cost import execution_cost
from sim.regime_observation import digest
from sim.group_ledger import read
from minute_table import OUT, month_table
from matched_fills import Bounded, Shortfall, LIMIT

PLAN = OUT / "scheduled-exit.json"
POLICY = "7f03592612a4f8eac61adad5d05c2f4c05dbf59fc5532a5586d0972a5eb3c75c"


def validate():
    assert digest(PLAN) == POLICY
    assert all(digest(OUT / f) == h for f, h in read(PLAN)["sources"].items())


class Scheduled(Bounded):
    def __init__(self, lag, costs, quotes):
        super().__init__(lag, costs)
        self.steps = {}
        self.closing = []
        self.quotes = quotes

    def assign(self, t, view, index, budget, held, goal):
        self.steps = dict(zip(view.panel.symbols, view.step, strict=True))
        return super().assign(t, view, index, budget, held, goal)

    def __call__(self, t, sym, delta, base, volume, estimate_cost, active):
        if not active or t % 3600 != 3599:
            return super().__call__(t, sym, delta, base, volume, estimate_cost, active)
        table = self.quotes(utc(t)[:7]).markets[sym]
        position = scheduled_exit(table, delta, float(self.steps[sym]), int(t), 42, LIMIT["participation"])
        if position.remaining != 0:
            raise Shortfall(f"预定平仓用量不足 {utc(t)} {sym} {position.remaining} {delta} {position.filled}")
        price = position.notional / abs(position.filled)
        assert price > 0 and math.isfinite(price) and t - 42 * 60 < position.last_second <= t
        cost = execution_cost(delta, base, price, volume, self.costs["slippage"], self.costs["commission"])
        self.closing.append(
            (utc(t), sym, delta, price, position.last_second - (t - 42 * 60), position.notional, cost)
        )
        self.tally["close"] += 1
        self.records.append([utc(t), sym, delta, base, "close", utc(position.last_second), price, cost])
        return cost
