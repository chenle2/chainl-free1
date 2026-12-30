from __future__ import annotations

import numpy as np
import pytest

from sim.funded_entry import interval, opening_events, pair_outcomes

SPEC = {"本金": 80, "复投": 0.25, "隔离": 1, "结果日": [1, 2, 7], "误差": 1e-6}


def test_preexisting_holder_and_partial_close_have_separate_cash_and_equity():
    original = np.zeros((4, 28))
    original[:, 0] = [80, 100, 102, 104]
    original[:, 1] = [100, 102, 104, 104]
    original[:, 17] = [80, 101, 102, 104]
    original[:, 18] = [101, 102, 104, 104]
    original[0, 20] = original[1, 21] = 30
    original[:, 2] = original[:, 13] = original[:, 1] - original[:, 0]
    original[:, 19] = original[:, 18] - original[:, 17]
    revised = original.copy()
    revised[1:3, 1] = [105, 103]
    revised[2:, 0] = [105, 103]
    revised[3, 1] = 103
    revised[1:3, 18] = [109, 103]
    revised[2:, 17] = [109, 103]
    revised[3, 18] = 103
    revised[1, 20] = revised[2, 21] = 40
    revised[:, 2] = revised[:, 13] = revised[:, 1] - revised[:, 0]
    revised[:, 19] = revised[:, 18] - revised[:, 17]
    assert interval(original, 1, [1, 2, 7]) == (0, 4)
    result = pair_outcomes(original, revised, 1, 0, 4, 0, 0, SPEC)
    assert result[0, 7] == 3 and result[0, 8] == 7 and result[0, 9] == pytest.approx(7 * 80 / 85)
    assert result[0, 15] == 4 and result[0, 10] == 0 and result[0, 11] == 40
    assert result[1, 7] == result[1, 8] == -1 and result[1, 2] == 4 * 86400
    assert result[2, 0] == 4 and np.isnan(result[2, 8])
    revised[1, 4] = 0.01
    with pytest.raises(ValueError, match="增量"):
        pair_outcomes(original, revised, 1, 0, 4, 0, 0, SPEC)


def test_opening_event_counts_both_symbols_once_and_rejects_tardy_match():
    trace = np.zeros((4, 16))
    trace[:, 0] = [900, 900, 1200, 4500]
    trace[2, 6] = 1
    ix, qty = opening_events(trace, np.array([0, 3600, 7200]), 15)
    np.testing.assert_array_equal(ix, [0, 1])
    np.testing.assert_array_equal(qty, [2, 1])
    trace[0, 0] += 60
    with pytest.raises(ValueError, match="时点"):
        opening_events(trace, np.array([0, 3600, 7200]), 15)


def test_failure_after_day_one_does_not_remove_matured_label():
    original = np.zeros((4, 28))
    original[:, [0, 1, 17, 18]] = 80
    revised = original.copy()
    revised[1:, 1] = 0
    result = pair_outcomes(original, revised, 0, 0, 4, 2, 0, SPEC)
    assert result[0, 0] == 0 and result[0, 8] == 0
    assert result[1, 0] == 2 and np.isnan(result[1, 7])
    with pytest.raises(ValueError, match="人工平仓"):
        pair_outcomes(original, original[:2], 0, 0, 2, 0, 0, SPEC)
