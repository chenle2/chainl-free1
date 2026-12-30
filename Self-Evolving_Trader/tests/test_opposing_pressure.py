from __future__ import annotations

import numpy as np
import pytest

from sim.opposing_pressure import decision_values, remove_conflicts


def audit_trial():
    signals = np.array(
        [[-1, 2], [2, -1], [-1, 2], [-1, 0], [0, 2], [-1, 2], [-1, 2], [-1, 2]], dtype=np.int64
    )
    admitted = np.ones((8, 2), dtype=np.bool_)
    tape = np.zeros((8, 60, 2, 5), dtype=float)
    tape[:, :, :, 0] = 100.0
    tape[1:, 11, 0, 0] = 103.0
    tape[:, :, :, 3:5] = 10.0
    tape[0, 12:, 0, 4] = 30.0
    tape[1, :12, 0, 4] = 30.0
    interest = np.full((8, 2), 0.01)
    months = np.array([[0, 6], [6, 8]])
    return signals, admitted, tape, interest, months


def test_before_order_cut_and_contract_change():
    signals, allow, tape, interest, months = audit_trial()
    known = decision_values(tape, interest, months, 12)
    assert np.isnan(known[[0, 6]]).all()
    np.testing.assert_allclose(known[1, 0], [np.log(1.03), 0.5, 0.01])
    saved = remove_conflicts(signals, allow, known, months, 0.01, 0.05, 1)
    tape[1, 12:] = np.nan
    tape[2:] = np.nan
    updated = decision_values(tape, interest, months, 12)
    np.testing.assert_array_equal(known[:2], updated[:2])
    after = remove_conflicts(signals, allow, updated, months, 0.01, 0.05, 1)
    for a, b in zip(saved, after, strict=True):
        np.testing.assert_array_equal(a[:2], b[:2])
    assert np.isnan(updated[2, 0, 1])
    with pytest.raises(ValueError):
        decision_values(tape, interest, months, 15)
    with pytest.raises(ValueError):
        decision_values(tape, interest, months[1:], 12)


@pytest.mark.parametrize(
    "mode,wanted",
    [
        (0, [0, 0, 0]),
        (1, [1, 2, 2]),
        (2, [1, 2, 2]),
        (6, [0, 0, 0]),
        (9, [1, 0, 0]),
        (11, [1, 2, 2]),
        (12, [3, 2, 2]),
    ],
)
def test_remove_by_contract_and_direction_not_rank(mode, wanted):
    signals, allow, tape, interest, months = audit_trial()
    known = decision_values(tape, interest, months, 12)
    chosen, permits, events = remove_conflicts(signals, allow, known, months, 0.01, 0.05, mode)
    np.testing.assert_array_equal(events[[1, 2, 3], [1, 0, 0]], wanted)
    np.testing.assert_array_equal(chosen[4:], signals[4:])
    np.testing.assert_array_equal(chosen[0], signals[0])
    if mode == 2:
        np.testing.assert_array_equal(chosen, signals)
        assert not np.any(permits[1:4, 0]) and np.all(permits[:, 1])
    else:
        np.testing.assert_array_equal(allow, permits)
        assert chosen[1, 0] == (0 if mode == 11 else 2)
        assert chosen[1, 1] == (0 if wanted[0] == 1 else -1)
    assert np.all(allow)


def test_short_and_long_use_opposite_signs_and_observe_missing_interest():
    signals, allow, tape, interest, months = audit_trial()
    known = decision_values(tape, interest, months, 12)
    known[1, 0, 2] = np.nan
    known[1, 1, :] = [-0.02, -0.1, 0.01]
    guarded, _, _ = remove_conflicts(signals, allow, known, months, 0.01, 0.05, 1)
    np.testing.assert_array_equal(guarded[1], [0, -1])
    loose, _, _ = remove_conflicts(signals, allow, known, months, 0.01, 0.05, 3)
    np.testing.assert_array_equal(loose[1], [0, 0])
    signals[2, 1] = -2
    reverse, _, _ = remove_conflicts(signals, allow, known, months, 0.01, 0.05, 1)
    assert reverse[2, 1] == -2
