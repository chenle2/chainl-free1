from __future__ import annotations

import numpy as np
import pytest

from sim.decision_evidence import (
    resample_blocks,
    shifted_effects,
    simultaneous_bounds,
    without_periods,
)
from sim.rotation_candidates import ranked_slots, unique_schedules


def test_weight_order_preserves_symbols_and_side_across_membership_turnover():
    scores = np.array([[-0.25, 0.25, 0.1], [0.2, 0.0, -0.18], [-0.25, 0.25, 0.0]])
    names = np.array([["C", "B", "D"], ["C", "B", "D"], ["A", "B", "E"]])
    targets = np.array([[-101, 20, 0], [0, 0, -5], [-8, 20, 0]])
    expected = np.array([[2, -1], [-3, 0], [-1, 2]])
    positions = ranked_slots(scores, names, np.array([[0, 2], [2, 3]]), targets)
    np.testing.assert_array_equal(positions, expected)
    distinct = unique_schedules(np.stack([expected, positions, -positions, positions]))
    assert distinct.tolist() == [0, 0, 2, 0]
    with pytest.raises(ValueError):
        ranked_slots(scores, names, np.array([[0, 3]]), targets)


def test_circular_shifts_hold_participation_fixed_and_preserve_cash():
    values = np.array([1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0])
    blocks = np.column_stack([values < 0, values > 0])
    shifts = shifted_effects(values, blocks)
    for i in range(len(values)):
        np.testing.assert_allclose(
            shifts[i], (-values[:, None] * np.roll(blocks, i, axis=0)).sum(0), atol=1e-10
        )
    np.testing.assert_allclose(shifts.mean(0), -values.sum() * blocks.mean(0))
    with pytest.raises(ValueError):
        shifted_effects(np.r_[values[:-1], np.nan], blocks)


def test_block_draws_preserve_joint_exposures_and_tail_length():
    a = np.arange(401, dtype=float) % 37
    x = np.stack((a, 11 - a, np.zeros_like(a)), axis=1)
    estimates = resample_blocks(x, 90, 500, np.random.default_rng(198))
    np.testing.assert_allclose(estimates[:, 0] + estimates[:, 1], 11)
    means, _, lower, joint, cut = simultaneous_bounds(x, estimates, 0.95)
    assert cut > 0 and np.all(joint[:2] <= lower[:2]) and np.isnan(joint[2])
    np.testing.assert_allclose(means, x.mean(0))
    time = 1672588800 + np.arange(401) * 86400
    _, (_, totals, _, residual) = without_periods(time, x, 28800)
    np.testing.assert_array_equal(residual, totals.min(0))
