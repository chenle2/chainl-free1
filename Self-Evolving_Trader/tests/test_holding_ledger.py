from __future__ import annotations

import numpy as np
import pytest

from sim.holding_ledger import audit


def instrument(stamp, column):
    assert column == 0
    return "X", 0.1, {86340: 10.0, 86400: 11.2, 90000: 9.2}[stamp]


def rates(first, last, col, name):
    assert col == 0 and name == "X"
    return [(h * 3600, 0.1) for h in range(first, last + 1)]


def mark_range(position, when):
    assert position.start == 86340 and when == 90000
    return 0.12, -0.08


def test_partial_closes_reconcile_by_execution_time_and_preceding_funding_quantity():
    fills = np.array(
        [
            [86340, 0, 3.0, 10.1, 0.03, 0, 0, 79.97, 15.15, 10.1],
            [86400, 0, -1.0, 11.1, 0.01, 1.0, 1, 80.66, 14.0, 10.1],
            [90000, 0, -2.0, 9.1, 0.02, -2.0, 1, 78.44, 10.0, 10.1],
        ]
    )
    days = np.zeros((2, 23))
    days[0, 1:7] = [79.97, 0, 0.03, 0, 1, 0]
    days[1, 1:7] = [78.44, -1, 0.03, 0.5, 0, 2]
    options = {"初始": 80.0, "窗口起点": 0, "偏移": 0, "容差": 1e-6, "浮盈阈值": 0.02}
    report = audit(fills, days, instrument, rates, mark_range, options)
    assert len(report) == 1
    row = report[0]
    assert row[8] == 2 and row[10] == 1 and row[-2] == 1
    assert row[18] == pytest.approx(-1.56)
    assert row[17] == pytest.approx(0.50)
    assert row[12] + row[13] + row[14] == pytest.approx(row[15])
    fills[2, 7] += 0.1
    with pytest.raises(ValueError, match="余额"):
        audit(fills, days, instrument, rates, mark_range, options)
