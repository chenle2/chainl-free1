from __future__ import annotations

import numpy as np
import pytest

from sim.capital_board import chronology


def test_daily_curve_is_after_costs_and_threshold_uses_unrounded_cash():
    first = (np.datetime64("2024-12-30") - np.datetime64("1970-01-01")).astype(int) * 86400 - 28800
    stamps = first + 86400 * np.arange(5)
    pnl = np.array([9.99999, 10.0, 17.4, 0.0, -2.9])
    ledger = np.zeros((len(stamps), 17))
    ledger[:, 1] = 80 + np.cumsum(pnl)
    ledger[:, 0] = ledger[:, 1] - pnl
    ledger[:, 13] = pnl
    ledger[:, 5] = pnl != 0
    ledger[:, 3] = ledger[:, 5] * 0.05
    ledger[:, 2] = ledger[:, 13] + ledger[:, 3]
    pause = np.array([False, False, False, True, False])
    result = chronology(80, ledger, pause, stamps, 10)
    assert result["hits"] == 2 and result["streak"] == 2 and result["status"] == "GTTPL"
    assert result["perHour"] == pytest.approx(pnl.sum() / 120)
    assert result["years"][0]["closing"] == result["years"][1]["opening"]
    assert result["years"][1]["days"] == 3
    pause[0] = True
    with pytest.raises(ValueError, match="停开期"):
        chronology(80, ledger, pause, stamps, 10)
    pause[0] = False
    ledger[3, 0] += 0.1
    with pytest.raises(ValueError, match="期初"):
        chronology(80, ledger, pause, stamps, 10)
