from __future__ import annotations

import numpy as np

from sim.early_cost import observe


def timeline():
    clock = np.arange(5) * 3600
    trades = np.zeros((6, 15))
    trades[:, :5] = [
        [900, 0, 0, -1, 100],
        [900, 1, 0, -1, 100],
        [8100, 0, 1, 1, 101],
        [8100, 1, 1, 1, 102],
        [11700, 0, 0, -1, 99],
        [15300, 0, 1, 1, 99],
    ]
    trades[[2, 3, 5], 14] = -1
    marks = np.full((5, 60, 2, 4), 100.0)
    marks[0, 29, :, 3] = [100.01, 99.85]
    marks[1, 14, :, 3] = [100.15, 100.2]
    rates = np.zeros((5, 2, 7))
    rates[:, :, 4] = 0.001
    return clock, trades, marks, rates, [2, 24, 15, 5, 2], 15


def test_fee_group_requires_confirmation_and_preserves_previous_fill_until_next_hour():
    args = timeline()
    answer = observe(*args)
    assert answer.first[0, 1].all() and not answer.first[0, 0].any()
    np.testing.assert_array_equal(answer.active[0, :, 0], [0, -1, -1, 0, 0])
    assert answer.values[0, 5] < 0 < answer.values[1, 5]
    assert not answer.values[0, 9] > 0
    marks = args[2]
    marks[1, 14, :, 3] = 98
    changed = observe(*args)
    assert not changed.first[0, 1].any() and changed.first[2, 1].all()


def test_incomplete_batch_is_not_attributed_to_together_and_future_reentry_does_not_leak():
    clock, trades, marks, hour, cfg, length = timeline()
    trades[2, 0] = 1080
    outcome = observe(clock, trades, marks, hour, cfg, length)
    assert not outcome.first[0, 1].any()
    initial = observe(*timeline())
    prices = timeline()[2]
    prices[1, 15:] = 1500
    prices[2:] = 2000
    earlier = observe(clock, timeline()[1][:2], prices, hour, cfg, length)
    np.testing.assert_array_equal(earlier.first[:, 1], initial.first[:, 1])
