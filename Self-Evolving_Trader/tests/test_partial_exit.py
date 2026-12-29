from __future__ import annotations

import pytest

from sim.observed_top import first_snapshot
from sim.partial_exit import partial_exit, quote_sequence


def book_setup():
    order = {
        "symbol": "A",
        "side": -1,
        "qty": "4",
        "fee": "0.0075",
        "entry": "2.5",
        "tick": "0.0001",
        "step": "1",
        "stop": "2.65",
        "snapshot": 1000,
    }
    account = {"trades": [order], "leverage": 3, "maintenance": 0.05}
    quotes = [
        ["A", 3601000, 3600001, 2.48, 2.49, 80, 2],
        ["A", 3601200, 3600010, 2.46, 2.47, 200, 300],
        ["A", 3611000, 3610800, 2.44, 2.45, 90, 2],
    ]
    first, items = first_snapshot(quotes, ["A"], 3600000, 2500, 90000)
    path = quote_sequence(quotes, "A", items["A"], 3600000, 2500, 90000)
    prices = [[2.5, 2.51, 2.49, 2.5, 200, 200, 500, 500] for _ in range(61)]
    marks = [v[:4] for v in prices]
    tape = {"A": (prices, marks, [[3600500, 0.001, 2.5], [3605000, 0.001, 2.5]])}
    costs = {"预算": 80, "交易费": 7.5, "滑点": 2, "日损": 4, "成交比例": 0.01}
    return account, 0, tape, {"A": path}, first, costs, 10.5


def test_partial_exit_uses_next_distinct_update_and_remaining_quantity_for_funding():
    values = book_setup()
    result = partial_exit(*values, 1.0)
    assert result["valid"] and result["batches"] == 2 and result["delay"] == 10.0
    trades = result["legs"]["A"]["exits"]
    assert [r["time"] for r in trades] == [3601000, 3611000]
    assert [r["qty"] for r in trades] == [2, 2]
    assert result["funding"] == pytest.approx(-0.015)
    assert result["net"] == pytest.approx(result["gross"] - result["fee"] - result["funding"])
    assert result["perHour"] == pytest.approx(result["net"] * 3600 / 3611)
    missing = partial_exit(*values, 0.5)
    assert not missing["valid"] and missing["net"] is None and missing["remaining"] == 2


def test_partial_exit_keeps_margin_checks_until_the_remainder_closes():
    values = book_setup()
    values[3]["A"][1]["received"] = 3671000
    values[3]["A"][1]["event"] = 3670500
    values[2]["A"][1][60][1] = 3.6
    result = partial_exit(*values, 1.0)
    assert not result["valid"] and result["error"] == "触及模拟强平" and result["at"] == 3600
    values[2]["A"][1].pop()
    report = partial_exit(*values, 1.0)
    assert not report["valid"] and report["error"] == "等待平仓期间标记缺失"
