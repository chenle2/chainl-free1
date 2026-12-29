from __future__ import annotations

import numpy as np
import pytest

from sim.continuous_cash import loss_fraction, run_section, score_days
from sim.leveraged_day import capacity, simulate
from sim.minute_delay import simultaneous
from sim.single_opportunity import horizons, subsets, summarize_days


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


def test_single_entry_stops_retries_and_excludes_missing_or_liquidated_paths():
    args = scenario(3, 1.8, 0.05)
    args[3][:, :, 5] = 1
    args[4][0, 15, 0, 3:] *= 1.1
    args[5][2, 16, 0, 2] = 60
    args[5][4, 18, 0, 1] = np.nan
    args[5][8, 28, 0] = [100, 120, 100, 120]
    args[4][8, 29, 0, 3:] *= 1.2
    weights = np.ones((24, 1))
    risk = np.zeros((24, 1))
    risk[8] = 1
    lengths = np.array([1, 3, 6])
    net, status, _ = horizons(*args[:6], risk, args[8], lengths, 0, 24)
    assert np.all(status[0] == -1)
    assert status[2, 0, 1, 0] == 1 and status[4, 0, 1, 0] == 2
    assert net[8, 0, 1, 0] > 10 and status[8, 0, 0, 0] == -2
    groups = subsets(args[6], weights, np.full((24, 1), "A"), "A", 0.125)
    rows, hits = summarize_days(net, status, groups, 10)
    assert rows[0, 0, 7] >= 10 and hits[8, 3, 0]
    assert rows[0, 7, 7] == 0 and not hits[:, 7].any()


def test_delay_requires_the_same_leg_to_fill_before_crediting_a_price_difference():
    args = scenario(2, 1.8, 0.05)
    identical = simultaneous(*args[:9], 0)
    assert np.all(identical[:, 8] > 0) and np.all(identical[:, 9] == 0)
    quotes = args[4]
    quotes[0, 17, 0, 0] = 97
    quotes[0, 18, 0, 3:] = 970000
    quotes[1, 18, 0, 3:] = 1100000
    later = simultaneous(*args[:9], 3)
    assert later[0, 8] == later[0, 4] and later[0, 9] > 0
    assert later[1, 4] > 0 and later[1, 6] == later[1, 8] == later[1, 9] == 0
    assert simulate(*args)[0] == 0
    assert identical[0, 4] * identical[0, 5] == pytest.approx(args[-1][0, 7])


def test_continuous_capital_uses_only_settled_cash_and_retains_the_initial_path():
    args = scenario(2, 1.8, 0.05)
    args[0] = np.arange(48) * 3600 + 16 * 3600
    args[1][0, 1] = 48
    for i in range(3, 8):
        args[i] = np.concatenate([args[i], args[i]])
    args[5][10, 30, 0] = [100, 115, 100, 115]
    args[4][10, 31, 0, 3:] = 110 * 10000
    args[8][3] = 0.5
    args[10] = 48
    args[-1] = np.repeat(args[-1], 2, axis=0)
    baseline = args[-1].copy()
    state = args[11].copy()
    assert simulate(*args)[0] == 0
    assert run_section(*args[:11], state, 1, baseline, 0, 4.0)[0] == 0
    np.testing.assert_array_equal(baseline, args[-1])
    assert baseline[0, 1] > 90 and baseline[1, 0] == pytest.approx(baseline[0, 1])
    values = score_days(args[0][0], baseline, state, 80.0, 0, -1, 10.0, [])
    assert values[13] > 90 and values[14:16] == [1, 1]
    assert values[8] == pytest.approx((state[0] - 80.0) / 48)
    assert loss_fraction(100.0, 80.0, 0.5, 0.05, 4.0, 1) == pytest.approx(0.045)
    assert loss_fraction(100.0, 80.0, 0.5, 0.05, 4.0, 2) == pytest.approx(0.04)
    assert loss_fraction(75.0, 80.0, 0.5, 0.05, 4.0, 2) == pytest.approx(0.05)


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
