from __future__ import annotations

import numpy as np
import pytest

from sim.entry_budget import combine, reserve
from sim.phase_prediction import crossing, outcomes, predict, recover
from sim.portfolio_rotation import combine_targets


def test_reconstruct_live_groups_and_forecast_without_suffix():
    raw = np.array([[0.25, -0.25, 0.1]] * 6 + [[-0.15, 0.25, 0.05]] * 6)
    weights = combine_targets(raw, 6, 1)
    np.testing.assert_allclose(recover(weights, 6), raw, atol=1e-10)
    forecasts = predict(weights, [(0, 12)], 6)
    np.testing.assert_allclose(forecasts[1, 4], weights[5])
    np.testing.assert_allclose(forecasts[4, 4], weights[6] + (raw[4] - raw[6]) / 6)
    assert forecasts[1, 6, 0] == 0
    assert not forecasts[5, :2].any()
    assert not forecasts[6, :6, 0].any()
    for t in range(1, len(raw)):
        prefix = predict(weights[:t], [(0, t)], 6)
        np.testing.assert_allclose(prefix, forecasts[:, :t], atol=1e-10)
    halves = np.concatenate([weights, weights])
    by_month = predict(halves, [(0, 12), (12, 24)], 6)
    np.testing.assert_allclose(by_month[:, 12:], forecasts)
    with pytest.raises(ValueError, match="超过输入上限"):
        recover(np.full_like(weights, 0.25), 6)


def test_threshold_and_budget_at_selection_boundary():
    current = np.array([[0.243, -0.19, 0.15], [0.24, -0.25, 0.17], [0.12, 0.19, 0.14]])
    chosen = np.array([[1, 0, 0], [1, -2, 0], [0, 0, 0]])
    positions = np.sign(chosen)
    spans = [(0, 3)]
    floor = np.full((1, 3), 5.0)
    base = reserve(current, chosen, positions, floor, spans, 0.15, 23.52, 0.23, 0.015, 1)
    check = np.array([[0, -0.23, 0.24], [0, 0, 0], [0.0, 0.2, 0.0]])
    mask = crossing(base, check, spans, floor, 23.52)
    assert np.flatnonzero(mask).tolist() == [1, 2]
    offers = np.where(mask, base, 0.0)
    priority = np.argsort(-abs(current), axis=1)
    wanted, added = combine(current, chosen, np.sign(offers), offers, priority)
    np.testing.assert_array_equal(wanted[chosen != 0], current[chosen != 0])
    assert added.sum() == 1 and added[0, 1] and 5 < -wanted[0, 1] * 23.52 < 6
    with pytest.raises(ValueError, match="先于原目标"):
        combine(current, chosen, np.sign(offers), offers, priority[:, ::-1])
    assert not reserve(current, chosen, positions, floor, spans, 0.15, 23.52, 0.23, 0.015, 6).any()


def test_prediction_outcomes_do_not_cross_rebalance_months():
    planned = np.array([[1, 0], [0, -1], [1, 1], [0, -2]])
    next_hour = np.array([[1, 1], [2, 0], [1, 1], [0, -1]])
    assert outcomes(planned, next_hour, [(0, 2), (2, 4)], 1).tolist() == [3, 1, 1, 1]
    assert not outcomes(planned, next_hour, [(0, 2), (2, 4)], 2).any()
