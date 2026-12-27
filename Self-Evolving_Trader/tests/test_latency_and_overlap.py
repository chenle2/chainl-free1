import numpy as np
import pytest

from sim.execution_lag import assess, matched_quote, quote_matrix, extract
from sim.holdings_overlap import aggregate, select_five
from sim.group_ledger import read
from sim.selection_effect import analyze, difference
from microstructure.watch import open_db


def test_execution_clock_first_record_and_same_order_size(tmp_path):
    db = open_db(tmp_path / "quotes.sqlite3")
    start = 3600
    for lag in (0, 5, 60, 180):
        ts = (start + lag) * 1000 + 500
        for i in (0, 1):
            db.execute(
                "INSERT INTO quotes VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    ts + i * 100,
                    "BTCUSDT",
                    100.0,
                    99.0 + i * 0.1,
                    101.0 + i * 0.1,
                    7.0,
                    1.0 + 2 * i,
                    None,
                    1,
                    ts - 100,
                ),
            )
    db.commit()
    db.close()
    extract(tmp_path, start, start + 3600, tmp_path / "observed.json", 18)
    records = read(tmp_path / "observed.json")
    quotes = quote_matrix(records)
    assert len(quotes) == 4
    costs = dict(spread=4.0, slippage=1.0, commission=5.0)
    original = dict(symbol="BTCUSDT", quantity=2.0, price=101.0, fee=0.1)
    denied = assess(quotes, 18, original, start, {}, costs, 5000)
    assert all(v["status"] == "一档数量不足" for v in denied.values())
    covered = assess(quotes, 18, dict(original, quantity=0.5), start, {}, costs, 5000)
    assert all(v["status"] == "可比" and v["lag"] == 0.5 for v in covered.values())
    quote = quotes[(start, 0, "BTCUSDT")]
    sale = matched_quote(quote, -4.0, costs, start * 1000, start * 1000 + 18000, 5000)
    assert sale["price"] < 99.0
    assert (
        matched_quote(quote, 1.0, costs, start * 1000, start * 1000 + 18000, 50)["status"] == "时点或时效不符"
    )


def test_duplicate_exposures_and_total_risk_are_measured_separately():
    w = np.zeros((3, 7, 20))
    w[:, :2, :4] = 0.25
    w[:, 2:4, 4:8] = -0.25
    w[:, 4, 8:12] = -0.25
    w[:, 5, 12:16] = 0.25
    w[:, 6, 16:20] = -0.25
    q = np.repeat([[1.0, 0.95, 0.91, 0.83, 0.80, 0.79, 0.76]], 3, axis=0)
    selected, raw, _ = select_five(w, q, 0.0, 0.0)
    diverse, shared, count = select_five(w, q, 0.0, 1.0)
    assert np.all(shared < raw) and not np.any(count)
    ordinary = aggregate(w, selected, 0.25, False)
    changed = aggregate(w, diverse, 0.10, True)
    assert np.max(abs(changed)) <= 0.10 and np.all(abs(changed).sum(1) <= abs(ordinary).sum(1) + 1.0e-9)
    assert np.array_equal(diverse[0], np.array([0, 2, 4, 5, 6]))


def test_group_difference_reconciles_to_contract_and_account_levels():
    accounts = {}
    terms = {}
    names = [f"order{i}" for i in range(7)]
    for i, key in enumerate(names):
        components = dict(
            direction=i,
            selection=-1.0,
            size=0.0,
            timing=None,
            spread=-0.5,
            implementation=None,
            fee=-0.5,
            funding=0.0,
            reserve=0.0,
        )
        row = dict(start=0, end=3600, net=i - 2.0, trades=0, gross=100.0, signed=-100.0, parts=components)
        accounts[key] = dict(rows=[row])
        terms[key] = [(0, 3600, "ABC", i - 0.5), (0, 3600, "DEF", -1.5)]
    booked = analyze(names, accounts, terms, 0, 3600)
    result = difference(booked, 5)
    assert result["delta"] == result["parts"]["direction"] == -1.0
    assert result["assets"] == dict(ABC=-1.0, DEF=0.0)
    terms[names[0]].pop()
    with pytest.raises(ValueError):
        analyze(names, accounts, terms, 0, 3600)
