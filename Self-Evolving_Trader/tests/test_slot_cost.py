from __future__ import annotations

import numpy as np
import pytest

from sim.range_selection import choose, prior_movement
from sim.slot_cost import attribution, separate, vary_costs, without


def test_monthly_signals_retain_the_base_and_only_use_prior_closes():
    n = 54
    close = 100 * np.exp(np.arange(n)[:, None] * np.array([0.002, 0.010, -0.003, -0.020]))
    weight = np.broadcast_to(np.array([0.4, 0.25, -0.28, -0.4]), close.shape).copy()
    enabled = np.ones_like(weight, dtype=bool)
    blocked = np.zeros_like(enabled)
    blocked[:, 3] = True
    original = np.zeros((n, 2), dtype=np.int64)
    original[26] = [1, 0]
    original[27] = [1, -3]
    weight[28:30, 1] = -0.4
    signal = prior_movement(close, weight, enabled, blocked, 0.125, 3)
    expanded = choose(original, weight, signal, 2)
    assert not expanded[:25].any()
    np.testing.assert_array_equal(expanded[25:28], [[2, -3], [1, 2], [1, -3]])
    assert 2 not in abs(expanded[28])
    close[26:] *= 8
    next_choice = choose(original, weight, prior_movement(close, weight, enabled, blocked, 0.125, 3), 2)
    np.testing.assert_array_equal(expanded[:27], next_choice[:27])
    base, empty, side, both, one = separate(original, expanded)
    assert not np.any(abs(both) == 4)
    assert empty[26, 1] == 0 and side[26, 1] == 2
    assert not side[25].any() and empty[25, 0] == one[25, 0] and one[25, 1] == 0
    assert not np.shares_memory(base, original)
    names = np.tile(["A", "B", "C", "D"], (n, 1))
    names[26] = ["B", "A", "C", "D"]
    no_b = without(both, names, "B")
    np.testing.assert_array_equal(no_b[25:27], [[0, -3], [0, 2]])
    assert both[26, 0] == 1


def test_effects_include_interaction_and_only_one_cost_changes():
    x = np.array([[1, 2, 1], [2, 4, 2], [5, 8, 3], [15, 20, 5]], dtype=float)
    a, b, total, joint = attribution(x)
    np.testing.assert_array_equal(a + b, total)
    np.testing.assert_array_equal(joint, [9, 10, 1])
    assert a[0] == 5.5 and b[0] == 8.5
    base = np.arange(15, dtype=float)
    stress = base.copy()
    stress[8:12] += 2
    for env, index in enumerate((10, 11, 8, 9), 2):
        assert np.flatnonzero(vary_costs(base, stress, env) != base).tolist() == [index]
    stress[4] += 1
    with pytest.raises(ValueError):
        vary_costs(base, stress, 3)
