from __future__ import annotations

import numpy as np
import pytest

from sim.profit_continuation import measure
from sim.risk_paths import Route, calendar, replay


def sample():
    clock = 1672588800 + 3600 * np.arange(24)
    lots = np.array([[[1.0], [1.0], [5.0]]])
    hour = np.zeros((24, 1, 7))
    hour[:, :, 4] = 0.001
    mid = np.full((24, 60, 1), 10.0)
    mid[0, 20:24, 0] = [11.2, 11.5, 11.0, 10.9]
    tape = np.repeat(mid[:, :, :, None], 5, axis=3)
    tape[:, :, :, 1] = 1100.0
    tape[:, :, :, 2] = 2000.0
    tape[:, :, :, 3] = 1100 * mid
    tape[:, :, :, 4] = 2000 * mid
    mark = np.repeat(mid[:, :, :, None], 4, axis=3)
    cfg = np.array([80.0, 2.0, 1.2, 0.25, 0.05, 15.0, 0.06, 0.05, 15, 1, 0.0005, 0.0002, 0.01, 0.0025, 28800])
    route = Route(np.tile([1, 0], (24, 1)), np.ones((24, 1)), calendar(1, cfg), np.ones(1, bool))
    return route, [(clock, np.array([[0, 24]]), lots, hour, tape, mark)], cfg


def test_recording_profit_does_not_change_prior_trades():
    src = sample()
    base = replay(*src, 0, 1, True)
    trial = measure(*src, 0, 1, True, np.zeros(5), 5)
    assert base[0] == trial[0] == 0
    np.testing.assert_array_equal(base[2], trial[2])
    np.testing.assert_array_equal(base[4], trial[4])
    assert trial[5][0, 0] > 10 and trial[5][0, 2] == 0


def test_retracement_exits_on_next_minute_and_actual_cash_can_miss_goal():
    src = sample()
    first = src[1][0][0][0]
    old = measure(*src, 0, 1, True, np.array([1.0, 10.5, 10.5, 0, 0]), 5)
    rule = np.array([4.0, 10.5, 15.0, 1.5, 10.1])
    new = measure(*src, 0, 1, True, rule, 5)
    assert new[0] == old[0] == 0 and len(new[4]) == len(old[4]) == 2
    observed = new[-1][0]
    assert observed[2] == first + 21 * 60 and observed[6] == 1
    assert new[4][-1, 0] == first + 23 * 60 and old[4][-1, 0] == first + 21 * 60
    assert new[2][0, 13] < 10 < old[2][0, 13]
    assert new[2][0, 13] == pytest.approx(new[4][:, 5].sum() - new[4][:, 4].sum())
    src[1][0][4][0, 21:, :, 3] *= 3
    future = measure(*src, 0, 1, True, rule, 5)
    np.testing.assert_array_equal(future[-1][0, 2:7], observed[2:7])
    assert len(future[4]) == 2


def test_adverse_flow_stops_extension_but_preserves_order_timing():
    src = sample()
    src[1][0][4][0, 16:21, :, 3] = 28000.0
    actual = measure(*src, 0, 1, True, np.array([4.0, 10.5, 15.0, 1.5, 10.1]), 5)
    assert actual[-1][0, 5] < 0 and actual[-1][0, 6] == 0
    assert actual[4][-1, 0] == src[1][0][0][0] + 21 * 60
