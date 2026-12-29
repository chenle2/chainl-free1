from __future__ import annotations

import numpy as np

from sim.carry_window import screen


def test_new_entry_suppression_and_mandatory_exit_are_distinct():
    times = np.array([22, 23, 24, 25, 31, 32]) * 3600
    weights = np.tile([-0.25, -0.21, 0.23, -0.22], (len(times), 1))
    selected = np.tile([-1, 0, 1, 0], (len(times), 1))
    zeros = np.zeros_like(weights)
    signals = weights, selected, zeros, times, zeros, zeros, 2
    unchanged, limited = screen(*signals, 1, 8, 20, 20)
    np.testing.assert_array_equal(unchanged, weights)
    assert limited[:, 0].tolist() == [1, 1, 0, 0, 0, 1]
    close, cap = screen(*signals, 2, 8, 20, 20)
    assert (close[2:5, 0] == 0).all() and (close[2:5, 2] == 0.23).all()
    assert (cap == limited).all()
    start, cap = screen(*signals, 5, 8, 20, 20)
    assert start[2, 0] == 0 and start[3, 0] == weights[3, 0] and cap[3, 0] == 0
    _, early = screen(*signals, 3, 8, 20, 20)
    assert early[0, 0] == 0 and early[-1, 0] == 1
