from __future__ import annotations

import numpy as np
import pytest

from sim.current_block import aggregate, append_rates, historical_gate


def test_closed_market_segment_round_trip_and_funding_sign():
    stamps = np.arange(2) * 3600 + 86400
    names = ["A", "B"]
    marks = np.ones((120, 2, 4))
    trades = np.broadcast_to(np.array([1.0, 1.2, 0.8, 1.0, 20.0, 30.0, 20.0, 30.0]), (120, 2, 8)).copy()
    limits = {n: {"step": 0.01, "minimum": 0.01, "notional": 5.0, "tick": 0.002} for n in names}
    events = [("A", 86400001, 0.01, 1.0), ("B", 90000002, -0.001, 1.05)]
    tape, tagged, units, market = aggregate(stamps, names, trades, marks, events, limits)
    assert tape.shape == (2, 60, 2, 5) and tagged.shape == (2, 60, 2, 4)
    np.testing.assert_array_equal(tape[1, 0, 0], trades[60, 0, 3:])
    assert units[2, 1] == 5 and market[1, 1, 2] == pytest.approx(-0.00105)
    assert market[0, 0, 2] == pytest.approx(0.01) and market[0, 1, 2] == 0
    with pytest.raises(ValueError):
        append_rates(stamps, names, events + events[:1])
    with pytest.raises(ValueError):
        append_rates(stamps, names, [("A", 86450001, 0.01, 1.0)])


def test_new_segment_reference_does_not_admit_unsettled_same_day_profit():
    prefix = -np.ones(100)
    exits = np.array([500.0, 5.0, 5.0, 5.0])
    available = np.ones(len(exits), dtype=bool)
    earlier = np.ones(len(prefix), dtype=bool)
    response = historical_gate(prefix, exits, earlier, available, [30, 90], 1)
    assert response.tolist() == [True, True, False, False]
    earlier[-2] = False
    blocked = historical_gate(prefix, exits, earlier, available, [30, 90], 1)
    assert not blocked.any()
