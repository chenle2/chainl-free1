from __future__ import annotations

import numpy as np
import pytest

from sim.observed_top import allocate, first_snapshot
from sim.public_marks import settle
from sim.quote_diagnostics import diagnostic_rows
from sim.relative_entry import observe


def test_first_snapshot_is_fixed_before_liquidity_review():
    rows = [
        ["A", 3020, 3010, 2.5, 2.501, 999, 999],
        ["A", 3000, 2995, 2.5, 2.501, 9, 99],
        ["A", 2990, 1000, 2.5, 2.501, 12, 99],
    ]
    at, beats = first_snapshot(rows, ["A"], 2000, 2500, 5000)
    assert at == 3000
    order = {
        "symbol": "A",
        "side": -1,
        "limit": "2.48",
        "minimum": "4.95",
        "tick": "0.001",
        "qty": "2",
        "step": "1",
        "mark": "2.5",
        "reference": "2.5",
    }
    planned = {"selected": [order], "published": 1800, "at": 2, "decisions": {"原版": ["A"], "暂停": []}}
    terms = {
        "滑点": 2,
        "交易费": 7.5,
        "单笔": 6,
        "止损": 0.06,
        "预算": 80,
        "日损": 0.8,
        "总额": 12,
        "成交比例": 0.01,
    }
    rules = {"max_spread": 20, "depth_multiple": 5}
    result = allocate(planned, beats, terms, rules)
    assert result["原版"]["skipped"] == {"A": "首档可见数量不足"}
    rows[1][5] = 10
    _, beats = first_snapshot(rows, ["A"], 2000, 2500, 5000)
    accounts = allocate(planned, beats, terms, rules)
    assert accounts["原版"]["gross"] == pytest.approx(4.999)
    assert accounts["暂停"]["gross"] == 0
    _, exit_quotes = first_snapshot([["A", 62001, 62000, 2.45, 2.451, 10, 10]], ["A"], 62000, 2500, 5000)
    trace = settle(
        accounts["原版"],
        0,
        {"A": ([[2.5, 2.51, 2.44, 2.45, 10, 10, 25, 25]], [[2.5, 2.51, 2.44, 2.45]], [])},
        exit_quotes,
        terms,
    )
    assert trace["valid"] and trace["net"] > 0
    planned["published"] = 2001
    with pytest.raises(ValueError, match="时间越界"):
        allocate(planned, beats, terms, rules)


def test_relative_signal_has_no_same_hour_close_or_time_leak():
    closes = np.full((32, 20), 100.0)
    closes[27, 0] = 92
    early = np.full_like(closes, 100)
    days = np.zeros_like(closes)
    tape = observe(closes, early, days, days, 24, 20)
    side = -np.ones_like(closes)
    assert not tape.blocked(side, 1, 1)[:28].any()
    assert tape.blocked(side, 1, 2)[28, 0]
    assert tape.blocked(side, 1, 8)[28, 0]
    closes[28:] = 1
    limited = observe(closes, early, days, days, 24, 20)
    np.testing.assert_array_equal(limited.blocked(side, 1, 1)[:29], tape.blocked(side, 1, 1)[:29])
    days[28, 0] = 22
    covered = observe(closes, early, days, days, 24, 20)
    assert not covered.blocked(side, 1, 8)[28, 0]


def test_delayed_analysis_must_not_change_preexisting_feedback():
    records = {
        "1/180/result.json": {
            "start": 901,
            "minutes": 180,
            "net": -0.2,
            "end": 11701110,
            "diagnostic": True,
            "real": False,
            "legs": [{"symbol": "X", "net": -0.2, "protected": True, "closed": 9000000}],
        },
        "1/180/quotes.json": {"captured": 11701200},
        "1/180/receipts/X.json": {"received": 11701500},
    }
    assert not diagnostic_rows({}, records, 11701300)
    ready = diagnostic_rows({}, records, 11701500)
    assert ready[0]["net"] == -0.2 and ready[0]["stops"][0]["at"] == 9000000
    records["1/180/result.json"]["net"] = -0.3
    with pytest.raises(ValueError, match="估算未对齐"):
        diagnostic_rows({}, records, 11701500)
