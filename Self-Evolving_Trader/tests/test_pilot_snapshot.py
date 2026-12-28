from __future__ import annotations

import json
import hashlib
import secrets
from fastapi.testclient import TestClient
import pytest

from sim.demo_preflight import DemoAccess, ProbeError, TEST, DEMO, signed_request
from sim.pilot_snapshot import validate_ledger
from sim.group_ledger import frozen
from web.monitor import create_app
from web.pilot_board import quote_valuation


def wallet():
    return dict(
        name=0,
        cash=79.99625,
        frozen=False,
        original=80.0,
        positions=dict(ABCUSDT=dict(name="ABCUSDT", qty=-5.0, entry=1.0, stop=1.06)),
        actions=[
            dict(
                at=1800000000, symbol="ABCUSDT", qty=-5.0, price=1.0, fee=0.00375, realized=0.0, action="开仓"
            )
        ],
        payments=[],
        issues=[],
        misses=[],
        curve=[dict(at=1800000000, cash=79.99625, net=79.99, reserve=0.00625)],
    )


def trial():
    t = 1800000000
    accounts = [validate_ledger(dict(wallet(), name=i), t, t) for i in range(4)]
    plan = dict(at=t, received=t * 1000 - 10000, orders=[dict(entry="1", qty="5", stop="1.06", side=-1)])
    return dict(
        paper=True,
        through=t,
        start=t,
        end=t + 900,
        profiles=accounts,
        plans=[plan],
        history=dict(
            years=list(range(2022, 2027)), months=list(range(48)), sizes=list(range(54)), recent=[69, 74]
        ),
    )


def test_ledger_and_streaming_quotes(tmp_path):
    t = 1800000000
    payload = trial()
    quotes = tmp_path / "quotes.json"
    frozen(quotes, dict(asof_ms=t * 1000, quotes=dict(ABCUSDT=[1.0, 0.991, 0.992, 10.0, 9.0, t * 1000])))
    fresh = quote_valuation(tmp_path, payload, t * 1000 + 500)
    assert fresh["usable"] and fresh["nav"] > 80.0
    assert not quote_valuation(tmp_path, payload, t * 1000 + 45000)["usable"]
    quotes.write_text(
        json.dumps(dict(asof_ms=t * 1000, quotes=dict(ABCUSDT=[1.0, 0.991, 0.992, 10.0, 3.0, t * 1000])))
    )
    inadequate = quote_valuation(tmp_path, payload, t * 1000 + 1000)
    assert not inadequate["usable"] and inadequate["nav"] is None and not inadequate["items"][0]["adequate"]
    with pytest.raises(ValueError):
        validate_ledger(dict(wallet(), cash=80.0), t, t)
    with pytest.raises(ValueError):
        validate_ledger(dict(wallet(), positions={}), t, t)
    repeated = wallet()
    repeated["actions"].extend(repeated["actions"][:1])
    with pytest.raises(ValueError):
        validate_ledger(repeated, t, t)


def test_dashboard_offline_status_and_integrity(tmp_path):
    t = 1800000000
    packet = trial()
    folder = tmp_path / "pressure-review" / "pilot-board"
    file = folder / f"{t}.json"
    with TestClient(create_app(tmp_path)) as client:
        assert "/pilot" in client.get("/").text and "/pilot.js" in client.get("/pilot").text
        assert "application/javascript" in client.get("/pilot.js").headers["content-type"]
        assert client.get("/api/pilot").status_code == 503
        body = json.dumps(packet)
        frozen(file, dict(data=body, checksum=hashlib.sha256(body.encode()).hexdigest()))
        reply = client.get("/api/pilot")
        assert reply.status_code == 200 and reply.json()["stamps"] == [t]
        assert not reply.json()["live"]["usable"]
        export = client.get("/api/pilot", params={"through": t, "download": True})
        assert export.json() == packet and "attachment" in export.headers["content-disposition"]
        assert client.post("/api/pilot").status_code == 405
        assert client.get("/api/pilot", params={"through": t - 900}).status_code == 404
        file.write_text(body)
        assert client.get("/api/pilot").status_code == 503
        packet["paper"] = False
        body = json.dumps(packet)
        file.write_text(json.dumps(dict(data=body, checksum=hashlib.sha256(body.encode()).hexdigest())))
        assert client.get("/api/pilot").status_code == 503


def test_demo_request_rejects_matching_routes():
    demo = DemoAccess(secrets.token_hex(32), secrets.token_hex(32))
    assert "demo-fapi.binance.com" in DEMO and demo.key not in repr(demo) and demo.secret not in repr(demo)
    args = {"symbol": "ABCUSDT", "quantity": "5", "price": "1.000", "type": "LIMIT", "timeInForce": "IOC"}
    with pytest.raises(ProbeError):
        signed_request(demo, "POST", "/fapi/v1/order", args, 1800000000000)
    with pytest.raises(ProbeError):
        signed_request(demo, "PUT", "/fapi/v1/order", args, 1800000000000)
    with pytest.raises(ProbeError):
        signed_request(demo, "POST", TEST, dict(args, timestamp=42), 1800000000000)
    outcome = signed_request(demo, "POST", TEST, args, 1800000000000)
    assert outcome.startswith("symbol=ABCUSDT&") and demo.key not in outcome and demo.secret not in outcome
