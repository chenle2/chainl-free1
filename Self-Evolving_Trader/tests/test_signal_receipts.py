from contextlib import closing
import hashlib
import json

import pytest

from microstructure.watch import open_db, atomic_json
from sim import book_receipt, paper
from sim.attribution import compare
from sim.group_ledger import read
from sim.reconcile import recompute

NAME = "ABCUSDT"
STEP = 3600
RULES = dict(step=0.1, minimum=0.1, notional=5.0)


def account(root):
    folder = root / "past"
    folder.mkdir()
    (root / "depth").mkdir()
    atomic_json(root / "quotes.json", dict(fixed=dict(perp=[NAME])))
    model = dict(
        spec=dict(kind="ensemble", symbols=[NAME]),
        scenario=dict(notional=500.0, costs=dict(commission=5.0, spread=2.0, slippage=1.0)),
    )
    atomic_json(folder / "model.json", model)
    signature = hashlib.sha256((folder / "model.json").read_bytes()).hexdigest()
    return folder / "paper.json", paper.new_account(model, signature, STEP)


def market(stamp, price):
    return dict(bids=[[price - 0.01, 100]], asks=[[price + 0.01, 100]], E=stamp - 5, received=stamp)


def test_receipt_clock_starts_after_upgrade_without_legacy_backfill(tmp_path):
    path, state = account(tmp_path)
    with closing(open_db(tmp_path / "quotes.sqlite3")) as db, db:
        db.execute(
            "insert into quotes values (?,?,?,?,?,?,?,?,?,?)",
            (3599000, NAME, 100.0, 99.99, 100.01, 50.0, 50.0, 1, 1, 3599000),
        )
    signal = dict(boundary=STEP, issued=3590, input_end=0, due=[], side={NAME: 0}, lag=0)
    paper.settle(tmp_path, path, state, signal, dict(quotes={}, rules={}), STEP)
    actual = read(path)
    assert actual["books_since"] == STEP
    assert not actual["forecasts"][0]["by_weight"] and not actual["trades"]
    assert not (path.parent / "books").exists()


@pytest.mark.parametrize("lag", [0, 60, 180])
@pytest.mark.parametrize("sizing", [False, True])
def test_signal_strategy_receipts_and_replayed_costs(tmp_path, lag, sizing):
    path, state = account(tmp_path)
    state["books_since"] = STEP
    paper.record_hour(state, STEP, {NAME: (100.0, 99.99, 100.01)}, books={})
    for hour, side in ((1, -1), (2, 1)):
        tick = hour * STEP
        allocation = (
            dict(weights={NAME: 0.6 * side}, threshold=0.005, due=True, restore=False) if sizing else None
        )
        signal = dict(
            boundary=tick,
            issued=tick - 60,
            input_end=tick - STEP,
            lag=lag,
            side={NAME: side},
            by_weight=sizing,
            allocation=allocation,
        )
        state["forecasts"].append(signal)
        stamp = (tick + lag) * 1000 + 3
        first = market(stamp, 100.0 + hour)
        paper.record_execution(path, state, signal, NAME, first, RULES, stamp, allocation, False)
        trade = read(path)["trades"][-1]
        assert trade["ts"] == stamp and trade["symbol"] == NAME
        paper.record_execution(
            path, state, signal, NAME, market(stamp + 230, 105.0), RULES, stamp + 230, allocation, False
        )
        assert len(state["trades"]) == hour
        assert book_receipt.read(path.parent, tick, trade)["book"] == first
        close = market((tick + STEP) * 1000 - 500, 101.0 + hour)
        atomic_json(tmp_path / "depth" / f"{tick + STEP}.json", {NAME: close})
        paper.record_hour(state, tick + STEP, {}, books={NAME: close})
        state["next"] = tick + STEP
    atomic_json(path, state)
    report = recompute(tmp_path, "past")
    assert report["fills"] == report["checked_books"] == 2
    table, _ = compare(tmp_path, ["past"], STEP, 3 * STEP)
    assert table[0][5] == 0
    assert table[0][12] == pytest.approx(sum(report["hourly_net"]))
    last = state["trades"][-1]
    price = last["price"]
    last["price"] = price + 0.01
    atomic_json(path, state)
    with pytest.raises(ValueError, match="模拟成交价"):
        recompute(tmp_path, "past")
    last["price"] = price
    original = state["trades"][0].pop("book_sha256")
    atomic_json(path, state)
    with pytest.raises(ValueError, match="缺少主动成交盘口摘要"):
        recompute(tmp_path, "past")
    state["books_since"] = 2 * STEP
    atomic_json(path, state)
    assert recompute(tmp_path, "past")["checked_books"] == 1
    report, _ = compare(tmp_path, ["past"], STEP, 3 * STEP)
    assert report[0][5] == 1 and report[0][6:8] == [None, None]
    state["trades"][0]["book_sha256"] = original
    state["books_since"] = STEP
    atomic_json(path, state)
    stored = book_receipt.location(path.parent, STEP, NAME)
    raw = json.loads(stored.read_bytes())
    raw["book"]["asks"][0][0] += 0.03
    atomic_json(stored, raw)
    with pytest.raises(ValueError, match="成交盘口摘要不符"):
        recompute(tmp_path, "past")
