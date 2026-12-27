import hashlib
import json
import csv
from io import StringIO

from fastapi.testclient import TestClient
import pytest

from microstructure.watch import atomic_json
from sim import paper
from sim.attribution import compare
from sim.live_table import tabulate
from sim.reconcile import recompute
from sim.valuation_intervals import daily_records, totals
from web.monitor import create_app, comparisons


def settled(tmp_path, *, issued):
    account = tmp_path / "example"
    account.mkdir()
    observed = tmp_path / "depth" / "observed"
    observed.mkdir(parents=True)
    symbol = "ABCUSDT"
    costs = dict(spread=4.0, slippage=1.0, commission=5.0)
    config = dict(spec=dict(symbols=[symbol]), scenario=dict(notional=10000.0, costs=costs))
    atomic_json(tmp_path / "quotes.json", dict(fixed=dict(perp=[symbol])))
    atomic_json(account / "model.json", config)
    digest = hashlib.sha256((account / "model.json").read_bytes()).hexdigest()
    state = paper.new_account(config, digest, 3600)
    q = {symbol: (100.0, 99.99, 100.01)}
    paper.record_hour(state, 3600, q, books={})
    level = dict(bids=[[99.99, 20]], asks=[[100.01, 20]], E=3600100)
    first = paper.book_fill(state["positions"][symbol], symbol, 5.0, 1.0, level, costs, 3600100)
    state["trades"].append(first)
    state["forecasts"].append(dict(boundary=3600, issued=3580, input_end=0))
    paper.record_hour(state, 7200, q, books={})
    raw = state["hours"][-1]
    signature = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    audit = dict(model=digest, missing=[symbol], digest=signature)
    if issued is not None:
        atomic_json(
            observed / "7200.json",
            dict(boundary=7200, issued_ms=issued, unavailable="depth", groups=dict(example=audit)),
        )
    debit = paper.charge(state, [(symbol, 7200001, 0.001, 100.0)])
    state["charges"].append(dict(time=7200, amounts=debit))
    for t, price in ((10800, 103.0), (14400, 101.5)):
        book = dict(
            bids=[[price - 0.01, 100]],
            asks=[[price + 0.01, 100]],
            received=t * 1000 - 1100,
            E=t * 1000 - 1200,
        )
        atomic_json(tmp_path / "depth" / (str(t) + ".json"), {symbol: book})
        paper.record_hour(state, t, q, books={symbol: book})
    state["next"] = 18000
    atomic_json(account / "paper.json", state)
    return state


def test_recent_never_splits_two_hour_sum_or_replaces_the_missing_hour(tmp_path):
    state = settled(tmp_path, issued=7400000)
    with TestClient(create_app(tmp_path)) as http:
        full = http.get("/api/recent?hours=3").json()
        item = full["rows"][0]
        assert item["combined"] == 1
        assert item["net"] == pytest.approx(state["mark"]["nav"]["ABCUSDT"])
        assert item["rate"] == pytest.approx(item["net"] / 3)
        assert item["last"] == state["hours"][-1]["pnl"]["ABCUSDT"]
        cut = http.get("/api/recent?hours=2").json()
        assert not cut["rows"] and cut["missing"][0]["group"] == "example"
        assert http.get("/api/recent?hours=1").json()["rows"][0]["combined"] == 0
        state["hours"].pop()
        state["mark"] = None
        atomic_json(tmp_path / "example" / "paper.json", state)
        pair = http.get("/api/recent?hours=2").json()["rows"][0]
        assert pair["combined"] == 1 and pair["last"] is None
        assert pair["net"] == pytest.approx(item["net"] - item["last"])


def test_two_hour_sum_uses_endpoint_books_preserving_missing_hour_rows(tmp_path):
    state = settled(tmp_path, issued=7400000)
    audit = recompute(tmp_path, "example")
    assert audit["completed"] == 3 and audit["valid"] == 1
    assert audit["hourly_net"][:2] == [None, None]
    assert len(audit["combined"]) == 1
    block = audit["combined"][0]
    assert block["index"] == 0 and block["end"] == 10800
    expected = state["mark"]["nav"]["ABCUSDT"]
    assert block["net"] + audit["hourly_net"][2] == pytest.approx(expected)
    assert totals(audit["hourly_net"], audit["combined"], 0, 3, 10000.0)[0] == pytest.approx(
        expected, abs=1.0e-6
    )
    assert comparisons(tmp_path, ["example"])[0]["rate"] == pytest.approx(expected / 3, abs=1.0e-6)
    summary, by_symbol = compare(tmp_path, ["example"], 3600, 14400)
    assert summary[0][10] == pytest.approx(0.5)
    assert by_symbol[0][-2] == pytest.approx(expected)
    table, hourly = tabulate(dict(example=audit), ["example"], 10000.0)
    assert table[0][7] == pytest.approx(expected / 3, abs=1.0e-6)
    assert hourly[0][2] is None and hourly[1][2] is None
    with pytest.raises(ValueError):
        compare(tmp_path, ["example"], 7200, 14400)
    with pytest.raises(ValueError):
        totals(audit["hourly_net"], audit["combined"], 1, 2, 10000.0)
    with TestClient(create_app(tmp_path)) as http:
        assert http.get("/api/summary.csv").status_code == 200
        assert http.get("/api/costs.csv").status_code == 200
        raw = http.get("/api/hourly.csv?group=example").content.decode("utf-8-sig")
        periods = list(csv.reader(StringIO(raw)))
        assert periods[1][4] == periods[2][4] == periods[1][6] == ""
        assert float(periods[2][9]) == pytest.approx(block["net"])
        assert float(periods[3][6]) == pytest.approx(expected)
    assert json.loads((tmp_path / "example/paper.json").read_text()) == state


@pytest.mark.parametrize("issued", [None, 7200000, 10800000])
def test_missing_or_late_evidence_never_counts_as_a_complete_hour(tmp_path, issued):
    settled(tmp_path, issued=issued)
    with pytest.raises(ValueError):
        compare(tmp_path, ["example"], 3600, 14400)
    if issued is None:
        audit = recompute(tmp_path, "example")
        assert not audit["combined"] and audit["usdt_per_hour"] is None
    else:
        with pytest.raises(ValueError):
            recompute(tmp_path, "example")


def test_unavailable_second_endpoint_is_never_valued_with_a_later_quote(tmp_path):
    settled(tmp_path, issued=7400000)
    atomic_json(tmp_path / "depth/10800.json", {})
    with pytest.raises(ValueError, match="端点"):
        compare(tmp_path, ["example"], 3600, 14400)


def test_complete_day_preserves_missing_hour_and_rejects_cross_midnight_allocation(tmp_path):
    state = settled(tmp_path, issued=7400000)
    start = 86400
    period = recompute(tmp_path, "example")["combined"][0]
    period = dict(period, start=start + 3600, end=start + 10800)
    records = [
        dict(
            start=start + i * 3600,
            end=start + (i + 1) * 3600,
            invalid=i in (1, 2),
            pnl={} if i in (1, 2) else {"ABCUSDT": 1.0},
        )
        for i in range(24)
    ]
    complete = dict(state, first=start, hours=records)
    result = daily_records(complete, [period])
    assert len(result) == 1 and result[0]["pnl"] == pytest.approx(22 + period["net"])
    assert not daily_records(dict(complete, hours=records[:-1]), [period])
    assert not daily_records(complete, [dict(period, start=start - 3600, end=start + 3600)])
