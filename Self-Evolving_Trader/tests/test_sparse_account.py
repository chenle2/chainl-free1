from __future__ import annotations

import numpy as np

from sim.partial_account import staged
from sim.sparse_account import empty_days, sparse


def test_skip_mask_avoids_overnight_inventory():
    target = np.zeros((24 * 6, 2), dtype=np.int64)
    target[[23, 2 * 24, 3 * 24 + 23, 4 * 24 + 23], 0] = 1
    active = np.array([True, True, True, True, False, True])
    np.testing.assert_array_equal(empty_days(target, active, 2), [False, False, False, False, True, True])
    np.testing.assert_array_equal(empty_days(target, active, 0), [False, True, False, False, True, True])


def test_empty_days_include_midday_reset_and_leave_each_calendar_record_unchanged():
    n = 24 * 7
    times = 16 * 3600 + np.arange(n) * 3600
    limits = np.array([[0, 32], [32, n]])
    unit = np.tile([[[0.01], [0.01], [5.0]]], (2, 1, 1))
    market = np.ones((n, 1, 7))
    market[:, :, 2] = 0.0
    market[:, :, 4] = 0.01
    tape = np.full((n, 60, 1, 5), 25.0)
    tape[:, :, :, 1:3] = 2000.0
    tape[:, :, :, 3:] = 50000.0
    marks = np.full((n, 60, 1, 4), 25.0)
    select = np.zeros((n, 2), dtype=np.int64)
    select[48:72, 0] = 1
    select[121:127, 0] = -1
    permission = np.ones((n, 1))
    cfg = np.array([80.0, 2, 1.2, 0.25, 0.05, 10.10, 0.06, 0.05, 15, 1, 0.0005, 0.0002, 0.01, 0.0025, 28800])
    include = np.array([False, False, True, True, True, True, False])
    skip = empty_days(select, include, 1)
    common = (times, limits, unit, market, tape, marks, select, permission, cfg)
    checks = []
    for accelerated in (False, True):
        book = np.array([80.0, 80.0, 0.0, 80.0, 0.0, 80.0, 80.0, 0.0])
        days = np.zeros((7, 28))
        days[:, 11] = np.inf
        trades = np.zeros((256, 16))
        for a, b in limits:
            run = (*common, int(a), int(b), book, 1, days, include, 1, trades, 3, 1)
            result = sparse(*run, skip) if accelerated else staged(*run)
            assert result == (0, -1, -1)
        checks.append((book, days, trades))
    for a, b in zip(*checks, strict=True):
        np.testing.assert_array_equal(a, b)
    assert checks[0][1][2, 20] > 0 and checks[0][1][3, 21] > 0
