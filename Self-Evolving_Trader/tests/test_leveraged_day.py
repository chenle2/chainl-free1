from __future__ import annotations

import numpy as np
import pytest

from sim.leveraged_day import capacity, simulate


def scenario(lev, size, mmr):
    ticks = np.arange(24) * 3600 + 16 * 3600
    period = np.array([[0, 24]])
    lot = np.array([[[0.001], [0.001], [5.0]]])
    market = np.zeros((24, 1, 7))
    market[:, :, 4] = 0.01
    quotes = np.ones((24, 60, 1, 5)) * 100
    quotes[:, :, :, 1:3] = 10000
    quotes[:, :, :, 3:] = 1000000
    marks = np.full((24, 60, 1, 4), 100.0)
    signals = np.ones((24, 2), dtype=np.int64)
    signals[:, 1] = 0
    allow = np.ones((24, 1))
    cfg = np.array([80, lev, size, 1, mmr, 10.10, 0.06, 0.05, 15, 1, 0.0005, 0.0002, 0.01, 0.0025, 28800])
    state = np.array([80.0, 80.0, 0.0, 80.0, 0.0])
    journal = np.zeros((1, 17))
    journal[:, 11] = np.inf
    return [ticks, period, lot, market, quotes, marks, signals, allow, cfg, 0, 24, state, 1, journal]


def test_unrealized_target_can_miss_when_closing():
    args = scenario(1, 0.5, 0.05)
    args[5][0, 20, 0] = [100.0, 130.0, 100.0, 130.0]
    args[4][0, 21, 0, 3:] = 121 * 10000
    status = simulate(*args)
    assert status[0] == 0
    ledger = args[-1][0]
    assert ledger[12] == 1 and ledger[5] == ledger[6] == 1
    assert 0 < ledger[13] < 10
    assert ledger[1] == pytest.approx(80 + ledger[2] - ledger[3] - ledger[4])
    assert (
        capacity(100.0, 80.0, 0) == 80
        and capacity(100.0, 80.0, 0.5) == 90
        and capacity(74.0, 80.0, 1.0) == 74
    )


def test_fixed_notional_independent_of_leverage_until_liquidation():
    a = scenario(1, 0.5, 0.05)
    b = scenario(3, 0.5, 0.05)
    for x in (a, b):
        x[3][2, 0, 2] = 0.4
        assert simulate(*x)[0] == 0
    assert a[-1][0, 13] == pytest.approx(b[-1][0, 13])
    assert a[-1][0, 4] > 0 and a[-1][0, 11] > b[-1][0, 11]
    adverse = scenario(5, 3.0, 0.05)
    adverse[5][0, 16, 0, 2] = 74
    assert simulate(*adverse) == (1, 0, 16)
    assert adverse[-1][0, 11] <= 0


def test_missing_mark_or_infeasible_stop_not_a_win():
    m = scenario(1, 0.5, 0.05)
    m[5][0, 22, 0, 1] = np.nan
    assert simulate(*m) == (2, 0, 22)
    high = scenario(8, 4.8, 0.10)
    assert simulate(*high)[0] == 0
    assert high[-1][0, 16] > 0 and high[-1][0, 5] == high[-1][0, 13] == 0
