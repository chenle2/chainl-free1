from __future__ import annotations

import numpy as np
import pytest

from sim.family_coverage import coverage, daily_ceiling
from sim.flow_execution import excursion, trade_costs
from sim.flow_reversal import reserve_hours, reversal, splice


def test_early_price_and_open_interest_define_direction_only_before_entry():
    n = 66
    tape = np.ones((n, 60, 20, 5), dtype=float) * 100.0
    tape[30:, :, 0, 0] = 110
    tape[31, :12, 0, 0] = 108
    tape[31, :12, 0, 3] = 250.0
    marks = np.ones((n, 60, 20, 4), dtype=float) * 100.0
    allowed = np.ones((n, 20), dtype=bool)
    blocked = np.zeros_like(allowed)
    factors = np.full((n, 20, 17), np.nan)
    factors[31, 0, 1] = -0.005
    options = {
        "回看": 24,
        "趋势": 6,
        "确认": 12,
        "跳变": 0.12,
        "候选数": 12,
        "偏离": 1.25,
        "方案": list(range(9)),
        "主动": 0.05,
    }

    def intents():
        return reversal(tape, marks, allowed, blocked, factors, options)[0]

    known = intents()
    assert known[31, 0] == -1 and known[31, 2] == 0 and known[31, 5] == 0
    tape[31, 12:, 0] *= 20
    np.testing.assert_array_equal(known[:32], intents()[:32])
    factors[31, 0, 1] = np.nan
    assert intents()[31, 0] == 0 and intents()[31, 1] == -1
    factors[31, 0, 1] = -0.005
    blocked[31, 0] = True
    assert intents()[31, 0] == intents()[31, 8] == 0


def test_fixed_entry_slot_is_reserved_even_after_failed_execution():
    dates = np.arange(48) * 3600 + 16 * 3600
    intents = np.ones(48, dtype=np.int64)
    intents[1:4] = -2
    active, slots = reserve_hours(dates, np.array([[0, 29], [29, 48]]), intents, 28800, 3)
    assert active[:5, 0].tolist() == [1, 1, 1, 0, 1] and slots[:5].tolist() == [
        True,
        False,
        False,
        False,
        True,
    ]
    assert slots[24] and slots[29] and not slots[23]
    original = np.full_like(active, -3)
    flag = np.arange(48) >= 24
    before = np.ones((48, 5))
    propose = before * slots[:, None]
    merged, permit = splice(original, before, active, propose, flag, False)
    np.testing.assert_array_equal(merged[:24], original[:24])
    np.testing.assert_array_equal(permit[24:], propose[24:])


def test_price_comparison_uses_only_identical_instruments_and_exact_horizon():
    n = 50
    stamps = np.arange(n) * 3600
    spans = np.array([[0, 20], [20, n]])
    tape = np.ones((n, 60, 1, 5)) * 100
    tape[:, :, :, 3:] = 10000
    tape[3, 14, 0, 0] = 105
    bars = np.zeros((n, 1, 7))
    bars[:, :, 4] = 0.01
    slots = np.zeros((n, 2), dtype=np.int64)
    slots[[0, 19], 0] = 1
    config = np.array([80.0, 2, 1.2, 0.5, 0.05, 10.1, 0.06, 0.05, 15, 1, 0.0005, 0.0002, 0.01, 0.0025, 28800])
    no_cost = trade_costs(config, 3)
    assert no_cost[10] == no_cost[11] == 0 and config[10] > 0.0001
    early, paths = excursion(stamps, spans, tape, bars, slots, np.ones((n, 1)), config, 12, [3, 24], 28800)
    assert len(early) == 2 and paths[0, 0, 1] == pytest.approx(500)
    assert np.isnan(paths[1]).all() and np.isnan(paths[0, 1]).all()
    assert paths[0, 0, -1] < paths[0, 0, -2] < 0


def test_family_diagnostic_separates_impossible_days_and_unknown_risk():
    targets = np.ones((3, 60, 24, 2))
    trades = np.ones((3, 60))
    flags = np.zeros_like(trades)
    pnl = np.ones_like(trades) * 11
    targets[:, 1] = 0
    trades[:, 1:3] = 0
    pnl[:, 1:3] = 0
    pnl[:, 3] = -5
    pnl[:, 4:6] = 8
    flags[1, 5] = 2
    phase, detail = daily_ceiling(targets, trades, pnl, flags, 10)
    assert phase[:7].tolist() == [4, 0, 1, 2, 3, 5, 4] and detail[1, 0] == 0
    main, blocks = coverage(np.arange(60) * 86400, phase, 30, 0)
    assert main[6] == 54 and main[10] == 31 and main[12] == 2 and blocks.shape == (31, 6)
    trades[0, 1] = 1
    with pytest.raises(ValueError):
        daily_ceiling(targets, trades, pnl, flags, 10)
