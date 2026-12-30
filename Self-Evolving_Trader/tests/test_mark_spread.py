from __future__ import annotations

import numpy as np
import pytest

from sim.mark_spread import admission, price_dislocation

SPEC = {
    "前期": 30,
    "近期": 10,
    "初判": 12,
    "风险小时": 24,
    "偏移": 28800,
    "跳幅": 0.12,
    "排除": "AAA",
    "信号": list(range(13)),
    "期限": [0, 3, 3, 3, 3, 3, 3, 3, 3, 1, 6, 3, 0],
    "基点": 30,
    "保留比": 0.5,
}


def period():
    clock = np.arange(48) * 3600 - 28800
    tape = np.ones((48, 60, 2, 5))
    mark = np.ones((48, 60, 2, 4))
    alerts = np.zeros((48, 2))
    open_interest = np.full((48, 2), 0.009)
    names = np.tile(["AAA", "BBB"], (48, 1))
    for h in (24, 45):
        tape[h - 1, -28:, :, 0] = [1.004, 0.9967]
        tape[h, :2, :, 0] = [1.004, 0.9967]
        tape[h, 2:12, :, 0] = [1.002, 0.998]
        tape[h, :12, 0, 3] = 4.0
    return clock, tape, mark, alerts, open_interest, names


def test_earliest_observation_cutoff_and_delisting():
    raw = period()
    trades, *_ = price_dislocation(*raw, SPEC)
    assert not trades[:, :, :24].any()
    assert trades[0, 1, 24] == -1 and trades[1, 1, 24] == 2
    assert trades[0, 3, 24] == 1 and trades[0, 4, 24] == -1
    assert trades[0, 5, 24] == -1 and trades[0, 6, 24] == 0
    assert trades[0, 1, 45] == 0 and trades[0, 9, 45] == -1
    raw[1][24, 12:] = np.nan
    raw[2][24, 12:] = np.nan
    early = price_dislocation(*(x[:25] for x in raw), SPEC)
    np.testing.assert_array_equal(early[0], trades[:, :, :25])
    raw[-1][-1, 0] = "CCC"
    with pytest.raises(ValueError, match="换月"):
        price_dislocation(*raw, SPEC)


def test_incomplete_or_extreme_marks_reject_signal():
    clock, tape, mark, blocked, oi, names = period()
    mark[23, 59, 0, 3] = np.nan
    mark[10, 15, 1, 2] = 0.8
    result = price_dislocation(clock, tape, mark, blocked, oi, names, SPEC)
    assert result[0][0, 1, 24] == 0
    mark[10, 15, 1, 2] = 1.0
    tape[24, 2:12, 1, 4] = 0.0
    assert price_dislocation(clock, tape, mark, blocked, oi, names, SPEC)[0][0, 1, 24] == 0


def test_resuming_new_source_does_not_enable_prior_overnight_exposure():
    active = np.array([True, True, False, False, True, True])
    calendar = np.tile(np.array([2.0, 0, 0, 0, 1.2, 0.25, 10.1, 0.05]), (6, 1))
    mixed, enabled = admission(active, False, calendar)
    assert enabled.all()
    np.testing.assert_array_equal(mixed[:, 0], [2, 0, 0, 0, 2, 2])
    independent, _ = admission(active, True, calendar)
    assert not independent[:, 0].any()
    np.testing.assert_array_equal(mixed[:, 1:], calendar[:, 1:])
    assert (calendar[:, 0] == 2).all()
