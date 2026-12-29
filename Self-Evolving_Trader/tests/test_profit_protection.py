from __future__ import annotations

import numpy as np
import pytest

from sim.profit_protection import protection, split_positions


def series():
    entry = np.array([900.0, 0.0, 10.0, 10.0, 0.05, 0.0, 0.0, 79.95, 50.0, 10.0])
    exits = np.array([[1200.0, 0.0, -10.0, 10.5, 0.0525, 5.0, 1.0, 84.8975, 42.0, 10.0]])
    clock = np.array([0])
    hour = np.zeros((1, 1, 7))
    hour[:, :, 4] = 0.001
    tape = np.zeros((1, 60, 1, 5))
    tape[:, :, :, 0] = 10.0
    tape[:, :, :, 1:3] = 1_000
    tape[:, :, :, 3:] = 10_000
    mark = np.full((1, 60, 1, 4), 10.0)
    mark[0, 15, 0] = [10, 10.25, 10, 10.25]
    mark[0, 16, 0] = [10.25, 10.25, 10.03, 10.03]
    terms = np.array([80, 2, 1.2, 0.5, 0.05, 10.1, 0.06, 0.05, 15, 1, 0.0005, 0.0002, 0.01, 0.0025, 28800])
    return entry, exits, clock, hour, tape, mark, 1.0, terms


def test_trailing_guard_waits_for_a_closed_mark_and_uses_next_available_price():
    scene = series()
    initial = protection(*scene, np.array([0.0, 0.0, 0.0, 0.0]))
    assert initial[0] == pytest.approx(4.8975) and initial[8] == 0
    tested = protection(*scene, np.array([0.02, 0.004, 1.0, 1.0]))
    assert tested[4:8].tolist() == [900, 960, 1020, 1020]
    assert tested[0] < 0 and tested[8] == 10
    reduced = protection(*scene, np.array([0.02, 0.004, 1.0, 0.5]))
    assert reduced[8] == 5 and reduced[9] == 1200
    assert reduced[0] == pytest.approx(0.5 * (initial[0] + tested[0]))


def test_same_liquidity_is_not_consumed_twice_and_split_exit_is_one_trade():
    entry, _, *data = series()
    orders = np.array(
        [
            [1020.0, 0.0, -4.0, 10.1, 0.0202, 0.4, 1.0, 80.0, 21.0, 10.0],
            [1080.0, 0.0, -6.0, 10.2, 0.0306, 1.2, 1.0, 81.0, 13.0, 10.0],
        ]
    )
    result = split_positions(np.vstack([entry, orders]))
    assert len(result) == 1 and len(result[0][1]) == 2
    trial = protection(*result[0], *data, np.array([0.02, 0.004, 1.0, 1.0]))
    assert trial[8] == 0 and trial[7] == -1 and trial[9] == 1080
    with pytest.raises(ValueError):
        split_positions(np.vstack([entry, orders[0]]))
