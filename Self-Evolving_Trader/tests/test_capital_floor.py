from __future__ import annotations

import numpy as np
import pytest

from sim.capital_floor import minimum_budget, trapped


def test_floor_uses_the_lowest_remaining_legal_amount_and_marks_only_absorbing_balances():
    month = np.array([[0, 24], [24, 48]])
    lots = np.ones((2, 3, 2))
    lots[0, 2] = [5, 7]
    lots[1, 2] = [5, 4]
    values = minimum_budget(month, lots, np.arange(48) * 3600, 1.0002)
    limits = np.minimum.accumulate(values[::-1])[::-1]
    assert limits[0] == pytest.approx(4.0008)
    ledger = np.zeros((4, 17))
    ledger[:, 1] = [2.5, 2.1, 2.1, 2.1]
    ledger[2:, 15] = [8, 5]
    data = trapped(ledger, limits[:4], np.array([6, 10, 11, 12]), 80, 0.5, 1.8)
    assert data[:3] == (1, 23, 13)
    assert data[-1] == pytest.approx(4.0008 - 2.1 * 1.8)
    ledger[-1, 5] = 1
    with pytest.raises(ValueError):
        trapped(ledger, limits[:4], np.array([6, 10, 11, 12]), 80, 0.5, 1.8)


def test_long_cash_wait_with_sufficient_budget_is_not_insolvency():
    daily = np.zeros((7, 17))
    daily[:, 1] = 80.0
    assert trapped(daily, np.full(7, 5.001), np.zeros(7), 80, 0.5, 0.6) == (-1, 0, 0, 0)
