from __future__ import annotations

import numpy as np

from sim.reentry_reserve import reserve, state_at


def test_rank_priority_decided_without_current_fills():
    clock = np.arange(6) * 3600
    selected = np.tile([1, -1, 0], (6, 1))
    queue = np.tile([0, 1, 2], (6, 1))
    orders = np.zeros((2, 15))
    orders[:, 0] = [900, 11700]
    orders[:, 1] = 0
    orders[:, 2] = [0, 1]
    orders[:, 3] = [3, -3]
    orders[1, 14] = 3
    info = state_at(clock, orders, selected, queue, 15)
    assert np.flatnonzero(info.prior[:, 0]).tolist() == [1, 2, 3]
    untouched = np.ones_like(selected, dtype=float)
    reduced = untouched.copy()
    reduced[0, 0] = 0.5
    withheld = reserve(info, untouched, reduced, 4)
    assert withheld[:, 1].tolist() == [0, 0, 0, 0, 1, 1]
    assert withheld[:, 0].tolist() == [0.5, 1, 1, 1, 1, 1]
    assert reserve(info, untouched, reduced, 7)[:, 1].tolist() == [0, 0, 0, 1, 1, 1]
    empty = state_at(clock, orders[:0], selected, queue, 15)
    assert reserve(empty, untouched, reduced, 4)[:, 1].tolist() == [0, 1, 1, 1, 1, 1]
    np.testing.assert_array_equal(withheld[0], reserve(empty, untouched, reduced, 4)[0])
    np.testing.assert_array_equal(reserve(info, untouched, reduced, 1), reduced)


def test_higher_rank_stays_eligible_and_previous_limits_are_respected():
    clock = np.arange(3) * 3600
    queue = np.tile([1, 0, 2], (3, 1))
    selected = np.ones_like(queue, dtype=float)
    state = state_at(clock, np.empty((0, 15)), selected, queue, 18)
    original = selected.copy()
    original[:, 2] = 0
    smaller = original.copy()
    smaller[:, 0] = 0.5
    np.testing.assert_array_equal(reserve(state, original, smaller, 2), smaller)
    assert not reserve(state, original, smaller, 5)[:, 1].any()
    np.testing.assert_array_equal(reserve(state, original, smaller, 6), original)
