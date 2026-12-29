from __future__ import annotations

import numpy as np

from sim.boundary_liquidity import boundary_plan, predicted_depth


def test_liquidity_deadline_uses_only_previous_hours_and_the_right_side():
    n = 48
    times = np.arange(n) * 3600 + 16 * 3600
    tape = np.ones((n, 60, 2, 5))
    tape[:, :, :, 1:3] = 100.0
    tape[:, :, :, 3:5] = 1000.0
    tape[:, :, 1, 2] = 1000.0
    tape[:, :, 1, 4] = 10000.0
    names = np.tile(["A", "B"], (n, 1))
    slots = np.tile([1, -2], (n, 1))
    terms = np.ones((2, 3, 2))
    spans = np.array([[0, 30], [30, 48]])
    params = {"偏移": 28800, "每小时末段": 10, "参与": 0.01, "回看": 24, "最少": 6, "分位": 0.1}
    original = predicted_depth(times, spans, tape, names, terms, slots, params)
    assert np.flatnonzero(original[0]).tolist() == [23, 29, 47]
    np.testing.assert_array_equal(original[2][23], [100, 1000])
    tape[23:] = 100000.0
    changed = predicted_depth(times, spans, tape, names, terms, slots, params)
    np.testing.assert_array_equal(changed[2][23], original[2][23])
    flags = np.ones((n, 2))
    targets, active, blocked = boundary_plan(slots, flags, original, 144.0, 5)
    np.testing.assert_array_equal(np.flatnonzero(blocked), [23, 29, 47])
    assert not active[23].any() and not targets[23].any() and active[22].all()
    keep, freeze, _ = boundary_plan(slots, flags, original, 144.0, 7)
    np.testing.assert_array_equal(keep, slots)
    assert not freeze[23].any() and freeze[22].all()
    only, _, _ = boundary_plan(slots, flags, original, 144.0, 8)
    assert not only[29].any() and only[23].all()


def test_missing_depth_never_uses_another_contract_on_the_same_index():
    stamps = np.arange(12) * 3600
    names = np.tile(["B"], (12, 1))
    names[:9] = "A"
    data = np.ones((12, 60, 1, 5)) * 5000.0
    types = np.tile([-1, 0], (12, 1))
    stats = predicted_depth(
        stamps,
        np.array([[0, 12]]),
        data,
        names,
        np.ones((1, 3, 1)),
        types,
        {"偏移": 28800, "每小时末段": 10, "参与": 0.01, "回看": 24, "最少": 6, "分位": 0.1},
    )
    assert stats[3][-1, 0] == 2 and np.isnan(stats[2][-1, 0])
    _, _, gate = boundary_plan(types, np.ones((12, 1)), stats, 144, 5)
    assert gate[-1] and gate.sum() == 1
