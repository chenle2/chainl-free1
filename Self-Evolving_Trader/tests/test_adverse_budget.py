from __future__ import annotations

import numpy as np

from sim.adverse_budget import adverse_range, reserve, trailing_risk


def test_jump_observation_is_lagged_and_resets_at_universe_rotation():
    marks = np.full((96, 60, 2, 4), 100.0)
    marks[23, 20, 0, 1] = 118.0
    marks[24, 10, 0, 2] = 91.0
    prices, score = trailing_risk(marks, [(0, 74), (74, 96)], 3, 0.9)
    assert np.isnan(score[0, 23]).all() and np.isnan(prices[74]).all()
    assert np.isnan(score[1, 71]).all() and not np.isnan(score[1, 72]).any()
    assert np.isnan(score[0, 74:]).all()
    np.testing.assert_allclose(score[0, 24, 0], [0.18, 0.0])
    np.testing.assert_allclose(score[0, 25, 0], [0.18, 0.09])
    assert not score[2, 24, 0].any()
    marks[25:] = 50
    altered = adverse_range(marks, 3)
    np.testing.assert_allclose(altered[23], [[0.18, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(
        trailing_risk(marks, [(0, 74), (74, 96)], 3, 0.9)[1][:, :26], score[:, :26], equal_nan=True
    )


def test_sizing_never_reopens_suppressed_targets():
    target = np.array([[-0.25, 0.25, -0.25]])
    old = np.array([[1.0, 1, 0]])
    price = np.full_like(target, 10)
    risk = np.zeros((3, 1, 3, 2))
    risk[0, :, :, 0] = 0.2
    cfg = [0, 24, 15, 5, 2, 0.06, 5, 0.8]
    scale, _, _ = reserve(target, old, target, price, risk, price * 0.0001, 2, 3, cfg)
    assert scale[0, 0] < 0.5 and scale[0, 1] == 1 and scale[0, 2] == 0
    locked, _, _ = reserve(target, old, target, price, risk, price * 0.0001, 2, 9, cfg)
    assert locked[0, 0] == 0.5 and locked[0, 2] == 0
    risk[:] = np.nan
    missing, _, available = reserve(target, old, target, price, risk, price * 0.0001, 2, 3, cfg)
    np.testing.assert_array_equal(missing, [[0.5, 0.5, 0]])
    assert not available.any()
