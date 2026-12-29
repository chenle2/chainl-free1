from __future__ import annotations

import numpy as np

from sim.reentry_limits import adjust, closing_history


def test_last_full_fill_must_be_visible_and_out_of_the_opening_minute():
    steps = np.arange(8) * 3600
    cutoff = steps + 900
    events = np.zeros((5, 15))
    events[:, 0] = [1200, cutoff[1] - 60, cutoff[1], cutoff[3] - 60, cutoff[4] - 60]
    events[:, 2] = [0, 2, 2, 2, 1]
    events[:, 3] = [-7, 3, 4, 5, 3]
    events[:, 14] = [0, -7, -4, -5, -3]
    info = closing_history(steps, [(0, 6), (6, 8)], events, 1, 15)
    assert np.isinf(info.age[1, 0])
    assert info.age[2, 0] == 3600 and info.direction[2, 0] == -1
    assert info.consecutive[3, 0] and not info.consecutive[4, 0]
    assert info.reason[4, 0] == 1 and not info.direction[6, 0]
    same = -np.ones((len(steps), 1))
    base = np.ones_like(same)
    scale, changed = adjust(info, same, base, 2, 6, 1)
    assert np.flatnonzero(changed).tolist() == [2, 3]
    assert scale[2, 0] == 0.5
    assert not adjust(info, same, base, 1, 6, 1)[1].any()
    assert np.flatnonzero(adjust(info, same, base, 2, 6, 3)[1]).tolist() == [3]
    assert np.flatnonzero(adjust(info, same, base, 2, 6, 4)[1]).tolist() == [4, 5]
    assert np.flatnonzero(adjust(info, -same, base, 2, 6, 5)[1]).tolist() == [2, 3]


def test_trigger_resets_on_flip_and_does_not_reactivate_existing_limits():
    steps = np.arange(10) * 3600
    rows = np.zeros((2, 15))
    rows[:, 0] = [840, 7 * 3600 + 840]
    rows[:, 2] = 2
    rows[:, 3] = [1, -1]
    rows[:, 14] = [-1, 1]
    snapshots = closing_history(steps, [(0, 10)], rows, 1, 15)
    past = closing_history(steps[:7], [(0, 7)], rows[:1], 1, 15)
    np.testing.assert_array_equal(past.direction, snapshots.direction[:7])
    signal = -np.ones((10, 1))
    allowed = np.ones_like(signal)
    allowed[1] = 0
    chosen, mask = adjust(snapshots, signal, allowed, 2, 6, 1)
    assert chosen[1, 0] == 0 and not mask[1, 0]
    assert not snapshots.consecutive[7, 0]
    assert mask[5, 0] and not mask[6, 0] and not mask[7, 0]
