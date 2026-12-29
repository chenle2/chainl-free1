from __future__ import annotations

import numpy as np

from sim.entry_gate import adjust, evidence, pause_entry, same_side_rank


def test_new_order_gate_is_side_specific_and_skips_insufficient_data():
    matrix = np.ones((3, 12, 2))
    matrix[:, :, 0] = np.arange(12) - 5
    matrix[2, 0, 0] = np.nan
    ranks = same_side_rank(matrix, 12)
    assert ranks[0, 0, 0] < 0.1 and ranks[0, 0, 1] == 0.5
    assert np.isnan(ranks[2, :, 0]).all()
    names = np.tile(np.arange(12), (3, 1))
    allowed = np.isfinite(matrix)
    flags = evidence(np.stack([matrix, matrix]), allowed, allowed, names, 12, 0.2)
    signal = np.array([[-1, 0], [-1, -2], [-1, 0]])
    original = signal.copy()
    blocked = pause_entry(signal, flags[1], 1)
    assert blocked.tolist() == [True, False, False]
    assert pause_entry(signal, flags[7], 7).tolist() == [True, True, False]
    assert pause_entry(signal, flags[10], 10).tolist() == [False, True, False]
    assert not flags[4][0, 0, 0] and flags[4][1, 0, 0]
    mask = adjust(np.ones((3, 12)), blocked)
    assert not mask.flags.writeable and not mask[0].any() and mask[1:].all()
    np.testing.assert_array_equal(signal, original)
    names[1:, 0] = 100
    repeated = evidence(np.stack([matrix, matrix]), allowed, allowed, names, 12, 0.2)
    assert not repeated[4][1, 0, 0]
