from __future__ import annotations

import sqlite3
from contextlib import closing

from microstructure.watch import open_db
from sim.quote_recheck import book_window, common_books, replay


def test_observed_books_reject_stale_depth_mismatches_and_unknown_requests(tmp_path):
    p = tmp_path / "quotes.sqlite3"
    with closing(open_db(p)) as db:
        rows = [
            (61000, "A", 10, 60000),
            (61000, "B", 10, 59500),
            (62501, "A", 10, 60000),
            (62501, "B", 10, 62000),
            (63000, "A", 10, 62500),
            (63000, "B", 0.4, 63000),
            (64000, "A", 10, 63700),
            (64000, "B", 4, 63700),
            (65000, "A", 10, 64800),
            (65000, "B", 10, 64800),
        ]
        db.executemany(
            "insert into quotes(ts,symbol,bid,ask,bid_qty,ask_qty,book_ms) values(?,?,1,1.01,1,?,?)", rows
        )
        db.commit()
    entries = {key: {"side": -1, "qty": 1} for key in ("A", "B")}
    raw = book_window(p, entries, 60000, 66000)
    books = common_books(raw, entries, 60000, 66000, 2500)
    assert [t for t, _ in books] == [64000, 65000]
    assert books[0][1]["B"]["multiple"] == 4
    with closing(sqlite3.connect(p)) as conn:
        assert conn.execute("select count(*) from quotes").fetchone()[0] == 10


def test_historical_diagnostic_is_distinct_and_preserves_first_eligible_observation():
    t = {
        "symbol": "X",
        "qty": 1,
        "entry": "5.2",
        "fee": "0.0039",
        "tick": "0.01",
        "step": "1",
        "side": -1,
        "stop": "5.51",
        "snapshot": 3000,
    }
    accounts = {"原版": {"trades": [t], "skipped": {}}, "暂缓": {"trades": [], "skipped": {"X": "未开仓"}}}
    spec = {"交易费": 7.5, "滑点": 2, "预算": 80, "采集秒数": 30, "成交比例": 0.01, "日损": 0.8}
    markets = {"X": ([[5, 5, 5, 5, 100, 100, 500, 500]], [[5, 5, 5, 5]], [])}
    ticks = [["X", 65000, 64000, 4.9, 5.0, 1, 8], ["X", 64000, 63900, 5.2, 5.3, 1, 2]]
    result = replay({"start": 0, "accounts": accounts}, markets, ticks, 60, spec, 2500)
    assert result["first"]["time"] == 64000 and result["fivefold"]["time"] == 65000
    assert result["diagnostic"] and not result["accepted"]
    low, high = result["sensitivity"]["原版"]["net"]
    assert low < 0 < high
    assert result["first"]["accounts"]["原版"]["net"] == low
    assert replay({"start": 0, "accounts": accounts}, markets, [], 60, spec, 2500)["first"] is None
