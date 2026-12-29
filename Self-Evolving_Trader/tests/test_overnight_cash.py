from __future__ import annotations

import numpy as np
import pytest

from sim.carry_difference import trace_difference
from sim.continuous_cash import run_section
from sim.overnight_cash import overnight, reconcile


def market():
    n = 48
    clock = np.arange(n) * 3600 + 16 * 3600
    spans = np.array([[0, n]])
    units = np.array([[[0.001], [0.001], [5.0]]])
    market = np.zeros((n, 1, 7))
    market[:, :, 4] = 0.01
    tape = np.full((n, 60, 1, 5), 100.0)
    tape[:, :, :, 1:3] = 10000
    tape[:, :, :, 3:] = 1_000_000
    mark = np.full((n, 60, 1, 4), 100.0)
    select = np.tile([1, 0], (n, 1))
    permit = np.ones((n, 1))
    params = np.array([80, 2, 1.2, 0.5, 0.05, 10.1, 0.06, 0.05, 15, 1, 0.0005, 0.0002, 0.01, 0.0025, 28800])
    return [clock, spans, units, market, tape, mark, select, permit, params]


def run(data, mode, active):
    cash = np.array([80.0, 80.0, 0.0, 80.0, 0.0, 80.0, 80.0, 0.0])
    ledger = np.zeros((2, 23))
    ledger[:, 11] = np.inf
    fills = np.zeros((20, 10))
    flag = overnight(*data, 0, 48, cash, 1, ledger, np.array(active, dtype=bool), mode, fills)
    if not flag[0]:
        reconcile(ledger, 80, 10, True)
    return flag, cash, ledger, fills[: int(cash[7])]


def test_remaining_lots_are_continuous_and_overnight_funding_is_charged_once():
    data = market()
    data[3][24, 0, 2] = 0.15
    control, capital, closed, fills = run(data, 0, [True, True])
    baseline = closed[:, :17].copy()
    baseline[:] = 0.0
    baseline[:, 11] = np.inf
    state = np.array([80.0, 80.0, 0.0, 80.0, 0.0])
    assert run_section(*data, 0, 48, state, 1, baseline, 1, 4) == control
    np.testing.assert_array_equal(baseline, closed[:, :17])
    assert len(fills) == 4
    status, held, daily, orders = run(data, 1, [True, True])
    assert status[0] == 0 and len(orders) == 2
    assert daily[0, 20] == daily[1, 21] > 0 and daily[-1, 20] == 0
    assert daily[0, 13] != daily[0, 19] and daily[0, 18] == daily[1, 17]
    assert daily[1, 4] == pytest.approx(orders[0, 2] * 0.15)
    assert held[0] == pytest.approx(80 + orders[:, 5].sum() - orders[:, 4].sum() - daily[1, 4])
    assert held[0] != capital[0]
    effect = trace_difference((closed, fills), (daily, orders), 80.0, 10.0)
    assert effect[0] == 1 and effect[5] == pytest.approx(held[0] - capital[0])
    assert effect[5] == pytest.approx(effect[6] - effect[7] - effect[8])
    assert effect[9] + effect[10] == pytest.approx(effect[11] + effect[12])
    _, _, paused, transactions = run(data, 1, [True, False])
    assert paused[0, 20] == paused[1, 5] == 0 and len(transactions) == 2


def test_carry_condition_cannot_use_the_next_open_or_count_unrealized_gains():
    data = market()
    data[5][23, 49, 0] = [102.0, 102.0, 102.0, 102.0]
    first = run(data, 2, [True, True])
    opposite = run(data, 3, [True, True])
    assert first[2][0, 20] > 0 and opposite[2][0, 20] == 0
    data[5][24, 0, 0] = [110.0, 110.0, 110.0, 110.0]
    altered = run(data, 2, [True, True])
    np.testing.assert_array_equal(first[2][0], altered[2][0])
    data[5][24, 0, 0] = [40.0, 100.0, 40.0, 60.0]
    assert run(data, 2, [True, True])[0] == (1, 24, 0)
    invalid = first[2].copy()
    invalid[1, 17] += 1
    with pytest.raises(ValueError):
        reconcile(invalid, 80, 10, True)
