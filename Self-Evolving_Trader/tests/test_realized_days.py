from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from sim.realized_days import calendar_days, cash_history, score


def test_beijing_fees_funding_and_incomplete_ends():
    steps = np.arange(72) * 3600
    marks = np.full((72, 60, 1, 4), 100.0)
    market = np.zeros((72, 1, 7))
    market[16, 0, 2] = 0.04
    events = np.zeros((2, 15))
    events[0, [0, 2, 3, 4, 5, 8, 11]] = [15 * 3600 + 900, 0, 1, 100, 0.05, -0.05, 79.95]
    events[1, [0, 2, 3, 4, 5, 8, 11, 14]] = [16 * 3600 + 900, 1, -1, 110, 0.055, 9.945, 89.855, 1]
    marks[16:, :, 0] = 110
    ledger = cash_history(steps, market, marks, events, 80.0, 0.0005, 0.0002, 2.0)
    dates, day = calendar_days(steps, ledger, np.zeros(72), 8)
    assert list(dates) == [57600, 144000]
    assert day[0, 0] == pytest.approx(9.905)
    assert ledger[15, 0] == pytest.approx(-0.05)
    assert day[0, 7] == pytest.approx(89.855)
    assert day[0, 4] == 0 and day[0, 5] == 1


def test_daily_target_no_transfer_between_days_or_bad_margin():
    begin = (date(2024, 2, 1) - date(1970, 1, 1)).days * 86400 - 28800
    midnight = begin + np.arange(60) * 86400
    rows = np.zeros((60, 11))
    rows[:, 7] = 100
    rows[:, 8] = 0.4
    rows[:, 0] = 10
    rows[0, 0] = 120
    rows[29, 0] = 9.99
    state = score(midnight, rows, 10, 30, 0.1, 8)
    assert state["months"] == 1 and state["windows"] == 1 and state["longest"] == 30
    rows[40, 8] = 0.1
    rows[45, 9] = 1
    status = score(midnight, rows, 10, 30, 0.1, 8)
    assert status["months"] == 1 and status["windows"] == 0 and status["longest"] == 29
    assert status["unpriced"] == status["marginDays"] == 1
    rows[:, 0] = 0
    rows[:, 6] = 100
    assert score(midnight, rows, 10, 30, 0.1, 8)["wins"] == 0
