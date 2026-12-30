from __future__ import annotations

import numpy as np
import pytest

from sim.recent_board import snapshot, trace, validate


def example():
    dates = 1798128000 + np.arange(5) * 86400
    ledger = np.zeros((5, 28))
    cash = np.array([11.0, -2.0, 0.1, 5.0, -3.0])
    ledger[:, 1] = 80 + np.cumsum(cash)
    ledger[:, 0] = ledger[:, 1] - cash
    ledger[:, 2] = cash + 0.15
    ledger[:, 3] = 0.1
    ledger[:, 4] = 0.05
    ledger[:, 5] = 1
    ledger[:, 13] = cash
    ledger[:, 17:19] = ledger[:, :2]
    ledger[0, 18] -= 2
    ledger[1, 17] -= 2
    ledger[0, 20] = ledger[1, 21] = 55
    ledger[:, 19] = ledger[:, 18] - ledger[:, 17]
    meta = {"状态": "0", "净额": cash.sum(), "每小时": cash.sum() / 120}
    return ledger, dates, meta


def test_new_sample_reports_cash_equity_and_control_separately(tmp_path):
    ledger, dates, account = example()
    rows = trace(ledger, dates, account)
    assert rows[0]["cash"] == 11 and rows[0]["equity"] == 9 and not rows[0]["hit"]
    assert rows[1]["equity"] == 0 and rows[-1]["balance"] == pytest.approx(91.1)
    assert snapshot(tmp_path, 0) is None
    outcomes = [
        {
            "mode": i,
            "days": rows,
            "net": 11.1,
            "rate": 11.1 / 120,
            "draw": 15.0,
            "hits": 0,
            "longRate": 1.0,
            "longNet": 1453 * 24.0,
        }
        for i in [0, 1]
    ]
    payload = {
        "paper": True,
        "study": 232,
        "through": 5 * 86400 + int(dates[0]),
        "profiles": [{"env": e, "accounts": outcomes} for e in [0, 1]],
    }
    payload["from"] = int(dates[0])
    validate(payload)
    rows[0]["funding"] += 0.1
    with pytest.raises(ValueError, match="日结"):
        validate(payload)
    ledger[-1, 18] += 0.1
    with pytest.raises(AssertionError):
        trace(ledger, dates, account)
