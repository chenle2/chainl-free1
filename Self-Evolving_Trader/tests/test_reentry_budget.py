from __future__ import annotations

import numpy as np
import pytest

from sim.conditional_fills import run_session
from sim.overnight_cash import reconcile
from sim.reentry_budget import budget_session, eligible


def market(side):
    t = 16 * 3600 + 3600 * np.arange(24)
    slot = np.array([[0, 24]])
    lot = np.array([[[1.0, 1.0], [1.0, 1.0], [5.0, 5.0]]])
    h = np.zeros((24, 2, 7))
    h[:, :, 4] = 0.001
    trades = np.full((24, 60, 2, 5), 10.0)
    trades[:, :, :, 1:3] = 2000
    trades[:, :, :, 3:] = 20000
    prices = np.full((24, 60, 2, 4), 10.0)
    prices[0, 20, 0, 2 if side > 0 else 1] = 9.35 if side > 0 else 10.65
    signals = np.tile([side, 2], (24, 1))
    access = np.ones((24, 2))
    cfg = np.array([80.0, 2.0, 1.2, 0.25, 0.05, 10.1, 0.06, 0.05, 15, 1, 0.0005, 0.0002, 0.01, 0.0025, 28800])
    return t, slot, lot, h, trades, prices, signals, access, cfg


def execute(data, rule):
    state = np.array([80.0, 80.0, 0.0, 80.0, 0.0, 80.0, 80.0, 0.0])
    days = np.zeros((1, 28))
    days[:, 11] = np.inf
    active = np.ones(1, bool)
    fills = np.zeros((150, 16))
    stats = np.zeros((1, 4), dtype=np.int64)
    log = np.zeros((48, 18))
    if rule < 0:
        plan = np.array([[2, 0, 0, 0, 1.2, 0.25, 10.1, 0.05]])
        code, *_ = run_session(
            *data, 0, 24, state, 1, days, active, plan, fills, np.zeros((1, 2), dtype=np.int64)
        )
        n = 0
    else:
        code, _, _, n = budget_session(*data, 0, 24, state, 1, days, active, 2, rule, 6, fills, stats, log, 0)
    assert code == 0
    reconcile(days, 80, 10, True)
    return days, fills[: int(state[7])], stats[0], log[:n]


@pytest.mark.parametrize("side", [1, -1])
def test_stop_reentry_uses_remaining_daily_room_once_and_keeps_other_position(side):
    data = market(side)
    expected, trades, _, _ = execute(data, -1)
    base, original, _, _ = execute(data, 0)
    np.testing.assert_array_equal(base, expected)
    np.testing.assert_array_equal(original, trades)
    _, adjusted, stats, events = execute(data, 1)
    np.testing.assert_array_equal(stats, [1, 1, 1, 0])
    event = events[0]
    assert event[0] == data[0][1] + 15 * 60 and event[3] == data[0][0] + 22 * 60
    assert event[2] == event[4] == side and event[5] == 2
    assert 0 < event[8] <= event[7] < event[6] and event[9] * event[17] <= event[16]
    assert event[16] < 2 and event[15] == 4
    np.testing.assert_array_equal(adjusted[adjusted[:, 1] == 1, :7], original[original[:, 1] == 1, :7])
    _, later, suppressed, signals = execute(data, 2)
    np.testing.assert_array_equal(suppressed, [1, 1, 0, 1])
    assert len(signals) == 1 and signals[0, 8] == 0
    assert not (later[:, 0] == data[0][1] + 15 * 60).any()
    assert (later[:, 0] == data[0][2] + 15 * 60).any()


def test_favorable_short_fill_cannot_increase_authorized_notional():
    data = market(-1)
    data[2][0, 0, 0] = 0.001
    data[2][0, 1, 0] = 0.001
    data[4][1, 15, 0, 3] = data[4][1, 15, 0, 1] * 10.2
    days, _, _, events = execute(data, 1)
    assert len(events) == 1
    row = events[0]
    assert 0 < row[8] < row[7] and row[9] / row[8] > row[10] * (1 + data[-1][13])
    assert row[7] * row[9] / row[8] * row[17] > row[16]
    assert row[9] * row[17] <= row[16] and days[0, 26] == 1


def test_prior_full_exit_must_be_known_and_cooldown_not_expired():
    memory = np.array([86400.0, -1.0, 2.0])
    assert eligible(memory, 86400, -1, 1, 6, 28800, 1.0, 1.0)
    assert not eligible(memory, 86399, -1, 1, 6, 28800, 1.0, 1.0)
    assert not eligible(memory, 86400 + 21600, -1, 1, 6, 28800, 1.0, 1.0)
    assert not eligible(memory, 86400, 1, 1, 6, 28800, 1.0, 1.0)
    assert eligible(memory, 86400, 1, 4, 6, 28800, 1.0, 1.0)
