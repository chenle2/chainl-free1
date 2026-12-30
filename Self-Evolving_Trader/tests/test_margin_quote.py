from __future__ import annotations

from decimal import Decimal

import pytest

from sim.delayed_book import evaluate_delay
from sim.depth_budget import adapt_order_set, visible_samples
from sim.margin_quote import enlarged_book, settle_exposure, sized_orders
from sim.observed_top import first_snapshot
from sim.visible_entry import attempts, replay


def market():
    order = {
        "symbol": "X",
        "side": -1,
        "tick": "0.001",
        "step": "1",
        "limit": "2.494",
        "minimum": "5.001",
        "qty": "3",
        "reference": "2.5",
        "mark": "2.5",
        "budget": "8",
    }
    terms = {"X": {"step": "1", "minimum": "1", "maximum": "5000", "tick": "0.001", "notional_max": "0"}}
    config = {"max_spread": 20, "depth_multiple": 5, "move": 25}
    fees = {"预算": 80, "单笔": 6, "日损": 4, "滑点": 2, "止损": 0.06, "交易费": 7.5, "成交比例": 0.01}
    params = {
        "时效毫秒": 2500,
        "有效数": 6,
        "最大末龄秒": 20,
        "观察秒": 180,
        "规则": list(range(9)),
        "最低倍数": 5,
    }
    return order, terms, config, fees, params


def test_timing_comparison_waits_for_first_shared_book_and_uses_same_end():
    order, terms, steps, fees, _ = market()
    start = 3600
    tick = start * 1000
    sizes = sized_orders([order], terms, [(2, 1.2)], 80, steps)
    activity = [
        ["X", tick + 1000, tick + 970, 2.5, 2.501, 999, 999],
        ["X", tick + 61000, tick + 60980, 2.48, 2.481, 999, 999],
        ["X", tick + 62000, tick + 61980, 2.5, 2.501, 999, 999],
        ["X", tick + 121000, tick + 116000, 2.5, 2.501, 999, 999],
        ["X", tick + 181000, tick + 180980, 2.501, 2.502, 999, 999],
    ]
    stamp, initial = first_snapshot(activity, ["X"], tick, 2500, 90000)
    end = tick + 3600000
    done, last = first_snapshot(
        [["X", end + 1200, end + 950, 2.44, 2.441, 999, 999]], ["X"], end, 2500, 90000
    )
    orders = {
        "at": start,
        "published": tick - 100,
        "selected": [order],
        "variants": sizes,
        "decisions": {"原版": {"X": True}},
    }
    book = {"received": stamp, "books": initial}
    exit_book = {"received": done, "books": last}
    prices = [[2.5, 2.51, 2.49, 2.5, 500, 500, 1250, 1250] for _ in range(60)]
    marks = [[2.5, 2.51, 2.49, 2.5] for _ in range(60)]
    funding = [(tick + 50000, 0.001, 2.5)]
    limits = {"年龄": 2500, "净利润触发": 10.5, "采集秒数": 90}
    preset = {"共同期限": 60, "杠杆": 2, "名义": [1.2], "延迟": [0, 1, 2, 3], "维护率": 0.05, "首档秒数": 60}
    rows = evaluate_delay(
        start, book, exit_book, activity, orders, {"X": (prices, marks, funding)}, fees, steps, limits, preset
    )
    original, missed, unknown, delayed = rows
    assert original["valid"] and original["net"] > 0
    assert missed["valid"] and missed["net"] == 0 and not missed["sameSize"]
    assert not unknown["valid"] and unknown["increment"] is None
    assert delayed["valid"] and delayed["sameSize"] and delayed["entryEffect"] > 0
    assert delayed["hours"] == original["hours"] and delayed["perHour"] == pytest.approx(
        delayed["net"] / original["hours"]
    )
    assert original["risk"]["funding"] < 0 and delayed["risk"]["funding"] == 0
    assert delayed["increment"] == pytest.approx(delayed["net"] - original["net"])


def test_depth_uses_past_quotes_and_rechecks_actual_liquidity_at_entry():
    order, terms, rules, fees, params = market()
    rows = [["X", i * 10000, i * 10000 - 100, 2.5, 2.501, 10 * i, 999] for i in range(1, 8)]
    values = visible_samples(rows, order, 70000, params)
    assert values == [Decimal(k * 10) for k in range(1, 7)]
    sized = sized_orders([order], terms, [(2, 1.8)], 80, rules)[0]
    proposal = adapt_order_set(sized, [order], terms, {"X": values}, 2, params, rules)
    assert proposal["orders"][0]["qty"] == "4"
    ts, books = first_snapshot(
        [["X", 81000, 80900, 2.5, 2.501, 19, 999], ["X", 82000, 81900, 2.5, 2.501, 99, 999]],
        ["X"],
        80000,
        2500,
        90000,
    )
    assert ts == 81000
    rejected = enlarged_book(proposal, ["X"], books, fees, rules, 0.05)
    assert rejected["gross"] == 0 and rejected["skipped"] == {"X": "首档可见数量不足"}
    _, next_book = first_snapshot([["X", 81000, 80900, 2.5, 2.501, 20, 999]], ["X"], 80000, 2500, 90000)
    assert enlarged_book(proposal, ["X"], next_book, fees, rules, 0.05)["gross"] > 0


def test_visible_slices_use_only_the_first_quote_in_each_minute_and_preserve_the_cap():
    order, terms, rules, fees, _ = market()
    fee = {**fees, "日损": 4.0}
    orders = sized_orders([order], terms, [(2, 1.2)], 80, rules)[0]["orders"]
    rows = [
        ["X", 1000, 900, 2.5, 2.501, 25, 999],
        ["X", 61000, 60700, 2.48, 2.481, 1000, 999],
        ["X", 62000, 61890, 2.5, 2.501, 1000, 999],
        ["X", 121050, 120400, 2.5, 2.501, 35, 999],
        ["X", 181100, 180900, 2.5, 2.501, 999, 999],
    ]
    _, first = first_snapshot(rows, ["X"], 0, 2500, 90000)
    quotes = attempts(first, rows, 0, 3, 2500)
    stamp, final = first_snapshot([["X", 301200, 300050, 2.44, 2.441, 999, 999]], ["X"], 300000, 2500, 90000)
    marks = [[2.5, 2.51, 2.49, 2.5] for _ in range(5)]
    price = [[2.5, 2.51, 2.49, 2.5, 500, 500, 1250, 1250] for _ in range(5)]
    data = {"X": (price, marks, [])}
    limits = {"leverage": 2, "maintenance": 0.05, "share": 0.2, "limit": 96.0, "goal": 10.5}
    args = (orders, {"X": [final["X"]]}, quotes, data, 0, stamp, fee, rules, terms, limits)
    initial, base = replay(*args, (0, 0, 1.0))
    assert initial[0][5] == 0 and base["valid"] and base["net"] == 0
    trace, actual = replay(*args, (3, 1, 1.0))
    assert [r[5] for r in trace] == [5, 0, 7, 26] and actual["valid"]
    assert max(r[6] for r in trace) <= sum(r[6] for r in trace) <= 96
    assert float(actual["legs"]["X"]["entries"]["qty"]) == 38.0
    marks[0][1] = 2.70
    evidence, risk = replay(*args, (3, 1, 1.0))
    assert len(evidence) == 1 and not risk["valid"] and risk["net"] is None


def test_larger_notional_is_not_implied_by_leverage_and_fast_move_precedes_stop():
    order, terms, rules, fees, _ = market()
    _, books = first_snapshot([["X", 1000, 950, 2.5, 2.501, 999, 999]], ["X"], 0, 2500, 90000)
    plans = sized_orders([order], terms, [(2, 1.8), (3, 1.8)], 80, rules)
    wallets = [enlarged_book(v, ["X"], books, fees, rules, 0.05) for v in plans]
    assert wallets[0]["trades"] == wallets[1]["trades"] and wallets[0]["margin"] > wallets[1]["margin"]
    exits = {"X": {"received": 241000, "timely": True, "book": {"bids": [[2.38, 900]], "asks": [[2.4, 900]]}}}
    trade = [[2.5, 2.56, 2.35, 2.4, 10000, 10000, 24000, 24000] for _ in range(4)]
    mark = [r[:4] for r in trade]
    history = {"X": (trade, mark, [[60000, 0.001, 2.5]])}
    rows = [settle_exposure(w, 0, 241000, history, exits, fees, 10.5) for w in wallets]
    assert rows[0]["net"] == rows[1]["net"] and rows[0]["funding"] < 0
    mark[1][1] = 3.4
    spike = [settle_exposure(w, 0, 241000, history, exits, fees, 10.5) for w in wallets]
    assert spike[0]["valid"] and not spike[1]["valid"]
    assert spike[1]["at"] == 60 and spike[1]["error"] == "触及模拟强平"
    assert spike[0]["legs"]["X"]["exits"][0]["reason"] == "单笔保护"
    mark[1][1] = 2.56
    exits["X"]["book"]["asks"][0][1] = 1
    report = settle_exposure(wallets[0], 0, 241000, history, exits, fees, 10.5)
    assert report["error"] == "首档平仓量不足"
    with pytest.raises(ValueError):
        settle_exposure(wallets[0], 0, 242000, history, exits, fees, 10.5)
