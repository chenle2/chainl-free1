import csv
import hashlib
from io import StringIO

import pytest
from fastapi.testclient import TestClient

from microstructure.watch import atomic_json
from sim import paper
from sim.recent import standings
from web.monitor import create_app

COIN = "ABCUSDT"
HOUR = 3600


def issue(folder, first, prices, size, lag, legacy):
    folder.mkdir()
    costs = dict(spread=2.0, slippage=1.0, commission=5.0)
    model = dict(
        spec=dict(kind="rate", symbols=[COIN]), scenario=dict(notional=10000.0, costs=costs), capital=10000.0
    )
    atomic_json(folder / "model.json", model)
    signature = hashlib.sha256((folder / "model.json").read_bytes()).hexdigest()
    state = paper.new_account(model, signature, first)
    for i, price in enumerate(prices):
        t = first + i * HOUR
        book = dict(bids=[[price - 0.01, 100]], asks=[[price + 0.01, 100]], E=t * 1000)
        paper.record_hour(state, t, {}, books={COIN: book})
        if i == 1:
            paid = paper.charge(state, [(COIN, t * 1000 + 1, 0.001, price)])
            state["charges"].append(dict(time=t, amounts=paid))
        if i == 0 and size:
            trade = paper.book_fill(state["positions"][COIN], COIN, size, 1.0, book, costs, t * 1000 + lag)
            state["trades"].append(trade)
        state["next"] = t + HOUR
    if legacy:
        state.pop("capital")
    atomic_json(folder / "paper.json", state)
    return state


def test_recent_uses_last_common_end_and_elapsed_hours(tmp_path):
    early = issue(tmp_path / "early", HOUR, [100, 101, 102, 103, 20], 3, 100, True)
    issue(tmp_path / "late", 2 * HOUR, [101, 102, 103], -2, 150, False)
    issue(tmp_path / "starting", 5 * HOUR, [20], 3, 100, False)
    table = standings(tmp_path, 2)
    assert (table["first"], table["through"], table["latest"]) == (2 * HOUR, 4 * HOUR, 5 * HOUR)
    assert table["positive"] == 1 and table["count"] == 3
    assert table["missing"] == [{"group": "starting", "reason": "运行时间不足"}]
    top, second = table["rows"]
    assert top["group"] == "early" and top["capital"] == 10000 and top["leader"] == COIN
    assert top["positions"] == 1 and top["orders"] == 0 and top["fees"] == 0
    assert top["net"] == pytest.approx(sum(r["pnl"][COIN] for r in early["hours"][1:3]))
    assert top["rate"] == pytest.approx(top["net"] / 2)
    assert top["funding"] == pytest.approx(0.303)
    assert top["last"] == early["hours"][2]["pnl"][COIN]
    assert second["orders"] == 1 and second["fees"] > 0 and second["drawdown"] > 0
    assert second["positions"] == 0 and second["leader"] is None
    assert second["laggard"] == COIN and second["negative"] < 0


def test_recent_does_not_merge_same_profit_at_distinct_fill_times(tmp_path):
    for name, stamp in (("alpha", 500), ("beta", 500), ("gamma", 501)):
        issue(tmp_path / name, HOUR, [100, 101, 103], 3, stamp, False)
    issue(tmp_path / "waiting", HOUR, [100, 101, 103], 0, 0, False)
    data = standings(tmp_path, 2)
    assert (data["unique"], data["positive"]) == (3, 3)
    assert [r["same"] for r in data["rows"]] == [["alpha", "beta"], ["alpha", "beta"], ["gamma"], ["waiting"]]
    flat = data["rows"][-1]
    assert flat["rate"] == 0 and flat["leader"] is None and flat["laggard"] is None
    reduced = standings(tmp_path, 1)
    assert reduced["unique"] == 2


def test_recent_csv_tracks_the_selected_period(tmp_path):
    with TestClient(create_app(tmp_path)) as http:
        assert http.get("/api/recent").status_code == 204
        assert http.get("/api/recent.csv").status_code == 404
        assert http.get("/api/recent?hours=0").status_code == 422
        assert http.get("/api/recent.csv?hours=169").status_code == 422
        assert http.get("/recent.js").status_code == 200
        assert 'id="recentHours"' in http.get("/").text
        issue(tmp_path / "long", HOUR, [100, 101, 103], 3, 500, False)
        issue(tmp_path / "short", 2 * HOUR, [101, 103], -1, 900, False)
        data = http.get("/api/recent?hours=2").json()
        assert len(data["rows"]) == len(data["missing"]) == 1
        uri = f"/api/recent.csv?hours=2&revision={data['revision']}"
        response = http.get(uri)
        assert response.status_code == 200 and "no-store" in response.headers["cache-control"]
        rows = list(csv.DictReader(StringIO(response.content.decode("utf-8-sig"))))
        assert len(rows) == 2 and all(None not in r and None not in r.values() for r in rows)
        assert rows[0]["账户"] == "long" and float(rows[0]["每小时净收益 USDT"]) == data["rows"][0]["rate"]
        assert rows[1]["账户"] == "short" and rows[1]["缺少排名的原因"] == "运行时间不足"
        assert rows[1]["净收益 USDT"] == ""
        issue(tmp_path / "additional", HOUR, [100, 101, 103], 3, 900, False)
        assert http.get(uri).status_code == 409
        assert http.get("/api/recent").json()["hours"] == 24


def test_recent_rejects_partial_contract_breakdown(tmp_path):
    issue(tmp_path / "ok", HOUR, [100, 101, 103], 3, 500, False)
    bad = issue(tmp_path / "gap", HOUR, [100, 101, 103], 1, 500, False)
    bad["hours"][-1]["pnl"].clear()
    atomic_json(tmp_path / "gap" / "paper.json", bad)
    table = standings(tmp_path, 1)
    assert [r["group"] for r in table["rows"]] == ["ok"]
    assert [r["group"] for r in table["missing"]] == ["gap"]
