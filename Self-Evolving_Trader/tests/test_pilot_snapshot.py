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


def timing_payload(at):
    start_ms = at * 1000
    contract = dict(
        symbol="ABCUSDT",
        side=-1,
        reference="1",
        entry="1",
        qty="5",
        tick="0.001",
        step="1",
        limit="0.998",
        stop="1.06",
        loss_at_stop="0.309",
        notional="5",
        minimum="5",
        visible="30",
        spread_bps="5",
        exchange=start_ms + 1100,
        snapshot=start_ms + 1140,
    )
    previous = dict(name="ABCUSDT", qty="-5", entry="1", stop="1.06", risk="0.306", status="维持原仓")
    current = dict(held=[previous], budget=".494", blocked=[], loss=".306")
    ongoing = [
        dict(scale=v, remaining=".494", orders=[], nominal="5", blocked=[], skipped=[]) for v in (1, 2)
    ]
    new = [
        dict(scale=v, remaining=".491", orders=[contract], nominal="5", blocked=[], skipped=[])
        for v in (1, 2)
    ]
    result = dict(current=current, profiles=ongoing, fresh=new)
    return dict(
        paper=True,
        action=at,
        before=start_ms - 100000,
        minutes=start_ms + 1000,
        verified=start_ms + 1150,
        created=start_ms + 1160,
        until=at + 60,
        previous="b" * 64,
        unavailable=[],
        events=dict(ABCUSDT=[start_ms + 1050, start_ms + 1100, start_ms + 1140]),
        oldest=50,
        result=result,
    )


def encode_file(file, body):
    s = json.dumps(body)
    file.parent.mkdir(exist_ok=True, parents=True)
    file.write_text(
        json.dumps(dict(data=s, checksum=hashlib.sha256(s.encode()).hexdigest())), encoding="utf8"
    )


def test_decision_during_and_after_quote_window(tmp_path):
    from web.prompt_board import arrivals

    base = tmp_path / "pressure-review" / "pilot-board"
    prior = trial()
    prior["proof"] = "b" * 64
    orig = prior["through"]
    at = orig + 900
    encode_file(base / f"{orig}.json", prior)
    body = timing_payload(at)
    encode_file(base.parent / "prompt-board" / f"{at}.json", body)
    assert arrivals(base, prior, at * 1000 - 1)["current"] is None
    displayed = arrivals(base, prior, at * 1000 + 1200)
    assert displayed["validUntil"] == at * 1000 + 3550
    assert displayed["current"] == body
    assert displayed["records"][0]["lag"] == 1160
    after = arrivals(base, prior, at * 1000 + 5000)
    assert after["validUntil"] < at * 1000 + 5000
    assert arrivals(base, dict(prior, through=at), at * 1000 + 1500)["validUntil"] == 0


def test_early_decision_uses_previous_paper_account(tmp_path):
    import time

    t = (int(time.time()) // 3600 - 2) * 3600
    at = t + 900
    base = tmp_path / "pressure-review" / "pilot-board"
    prior = trial()
    prior.update(proof="b" * 64, through=t, start=t, end=at)
    for p in prior["profiles"]:
        p["series"][-1][0] = t
    prior["plans"][0].update(at=t, received=t * 1000 - 23000)
    encode_file(base / f"{t}.json", prior)
    file = base.parent / "prompt-board" / f"{at}.json"
    body = timing_payload(at)
    encode_file(file, body)
    with TestClient(create_app(tmp_path)) as client:
        assert "时点核验" in client.get("/pilot").text
        raw = client.get("/api/pilot").json()
        assert raw["prompt"]["current"] == body and raw["asof"] > raw["prompt"]["validUntil"]
        assert "prompt" not in client.get("/api/pilot?download=1").json()
        for path, value in [
            (("previous",), "f" * 64),
            (("created",), at * 1000 + 4000),
            (("result", "current", "held", 0, "qty"), "-10"),
            (("result", "fresh", 0, "orders", 0, "qty"), "100"),
            (("result", "fresh", 1, "remaining"), "0.8"),
            (("events", "ABCUSDT", 0), at * 1000 - 700),
        ]:
            modified = timing_payload(at)
            loc = modified
            for key in path[:-1]:
                loc = loc[key]
            loc[path[-1]] = value
            encode_file(file, modified)
            current = client.get("/api/pilot").json()
            assert (
                current["through"] == t
                and current["prompt"]["error"]
                and current["prompt"]["validUntil"] == 0
            )
        assert client.post("/api/pilot").status_code == 405
