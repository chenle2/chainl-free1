from __future__ import annotations

import pytest

from sim.holding_compare import compare
from sim.public_marks import settle
from sim.start_windows import acceptance, spans


def sample():
    rules = {"预算": 80, "日损": 0.8, "交易费": 7.5, "滑点": 2.0, "成交比例": 0.01}
    trade = {
        "symbol": "A",
        "side": -1,
        "qty": "2",
        "fee": "0.00375",
        "entry": "2.5",
        "tick": "0.0001",
        "step": "1",
        "stop": "2.65",
        "snapshot": 1000,
    }
    wallet = {"trades": [trade], "skipped": {}}
    market = {
        "A": (
            [[2.5, 2.54, 2.35, 2.4, 400, 400, 960, 964] for _ in range(4)],
            [[2.5, 2.54, 2.35, 2.4] for _ in range(4)],
            [[60000, 0.001, 2.5]],
        )
    }
    books = {"A": {"received": 241000, "timely": True, "book": {"bids": [[2.38, 3]], "asks": [[2.4, 10]]}}}
    return wallet, market, books, rules


def test_settled_minute_path_and_funding_apply_once():
    wallet, market, books, spec = sample()
    result = settle(wallet, 0, market, books, spec)
    exit_price = 2.4 * 1.0002
    assert result["funding"] == pytest.approx(-0.005)
    assert result["net"] == pytest.approx(2 * (2.5 - exit_price) - 0.00375 - 2 * exit_price * 0.00075 + 0.005)
    assert result["legs"]["A"]["exits"][0]["reason"] == "到期"
    assert result["valid"]
    books["A"]["timely"] = False
    with pytest.raises(ValueError, match="盘口"):
        settle(wallet, 0, market, books, spec)


def test_gap_and_partial_liquidation_wait_for_next_complete_bar():
    wallet, market, books, spec = sample()
    market["A"][1][1][1] = 2.75
    market["A"][0][2][5] = 101
    market["A"][0][2][7] = 101 * 2.72
    outcome = settle(wallet, 0, market, books, spec)
    fills = outcome["legs"]["A"]["exits"]
    assert [v["time"] for v in fills] == [180000, 240000]
    assert [v["qty"] for v in fills] == [1, 1]
    assert fills[0]["price"] > 2.72 and fills[1]["price"] == 2.65
    assert outcome["valid"] and outcome["net"] < 0
    market["A"][1][0][1] = 2.75
    assert not settle(wallet, 0, market, books, spec)["valid"]


def test_duration_counts_one_same_position_once_and_aligns_all_rates_to_six_hours():
    wallet, quotes, books, spec = sample()
    holders = {"原版": wallet, "对照": wallet}
    grades = []
    for minutes, px in [(60, 2.44), (180, 2.45), (360, 2.40)]:
        bars, marks, rates = quotes["A"]
        history = {"A": ([bars[0]] * minutes, [marks[0]] * minutes, rates)}
        finish = minutes * 60000 + 1000
        books["A"]["received"] = finish
        books["A"]["book"]["asks"][0][0] = px
        accounts = {k: settle(w, 0, history, books, spec) for k, w in holders.items()}
        grades.append({"start": 0, "minutes": minutes, "finish": finish, "paper": True, "accounts": accounts})
    report = compare(holders, grades, 0, [60, 180, 360], 90000)
    main, same = report["rows"]
    assert report["distinct"] == 1 and same["sameAs"] == "原版"
    assert main["support"] and not same["support"] and main["change"][1] < 0
    assert main["rate"][0] == pytest.approx(main["net"][0] / (6 + 1 / 3600))
    grades[0]["accounts"]["对照"]["legs"]["A"]["exits"][0]["qty"] = 0
    with pytest.raises(ValueError, match="数量"):
        compare(holders, grades, 0, [60, 180, 360], 90000)


def test_inactive_branch_has_no_pnl_and_no_execution_cost():
    _, _, _, spec = sample()
    v = settle({"trades": [], "skipped": {"A": "暂缓"}}, 0, {}, {}, spec)
    assert v["nav"] == 80 and v["net"] == v["fee"] == 0 and not v["legs"]


def test_start_month_rollover_and_no_duplicate_2026_branch():
    assert list(spans(2023, 35, 12, 1)) == [((2025, 0), 11, 12), ((2026, 1), 0, 11)]
    assert list(spans(2023, 24, 12, 0)) == [((2025, 0), 0, 12)]
    full = [{"delta": 0.5, "trimmed": 0.1, "draw": -0.8, "risk": -0.1}]
    assert acceptance(full, [1] * 24 + [-1] * 12, 36, 24)[-1] == 1
    assert not acceptance(full, [1] * 23 + [-1] * 13, 36, 24)[-1]
    with pytest.raises(ValueError, match="起点"):
        acceptance(full, [1], 36, 24)
