from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from microstructure.watch import atomic_json
from sim import book_receipt
from sim.attribution import compare
from sim.basket import utc
from sim.forward_report import LABELS, CONTROL, PRIMARY, CANDIDATES, publish
from sim.group_ledger import frozen
from sim.regime_observation import digest
from sim.group_ledger import advance, cohorts, commit, initialize, read, validate_events, verify
from sim.reconcile import recompute
from web.monitor import create_app


def group_models(root):
    names = ["rising", "falling", "same"]
    for name in names:
        path = root / name
        path.mkdir(parents=True)
        model = dict(
            spec=dict(symbols=["AAAUSDT", "BBBUSDT"], seconds=3600, kind="rate"),
            capital=10000.0,
            lag_hours=1,
            fit_end=utc(0),
            ranking_end=utc(0),
            asof=utc(0),
            scenario=dict(notional=10000.0, costs=dict(spread=4.0, commission=5.0, slippage=1.0)),
        )
        atomic_json(path / "model.json", model)
    models, manifest = cohorts(root, names, 7200, 14400)
    return models, dict(manifest, delay=5, timeout=90)


def sample_event(manifest, boundary, price):
    entry = boundary * 1000 + 7000
    symbols = manifest["symbols"]
    quantities = {"AAAUSDT": 0.25, "BBBUSDT": 0.0}
    volume = {s: 1.0e8 for s in symbols}
    allocations = {}
    for name in manifest["versions"]:
        weights = {k: -v for k, v in quantities.items()} if name == "falling" else quantities.copy()
        allocations[name] = dict(
            rate=True,
            reinvest=False,
            weights=weights,
            volume=volume,
            threshold=0.005,
            due=boundary == manifest["start"],
            stride=6,
        )
    plans = dict(
        boundary=boundary,
        input_end=boundary - 3600,
        issued_ms=boundary * 1000 - 60000,
        due=["AAAUSDT"],
        targets=allocations,
    )
    funding = dict(boundary=boundary, rows=[["AAAUSDT", boundary * 1000, 0.001, price]])
    quotes = {s: [price, price - 0.01, price + 0.01] for s in symbols}
    book = dict(bids=[[price - 0.01, 200.0]], asks=[[price + 0.01, 200.0]], E=entry - 100)
    pre = {s: dict(book, received=boundary * 1000 - 5000, E=boundary * 1000 - 5100) for s in symbols}
    steps = dict(step=0.01, minimum=0.01, notional=5.0, tick=0.01)
    entries = {
        s: dict(book=book.copy(), time=entry, symbol=s, boundary=boundary, rules=steps) for s in symbols
    }
    if boundary == manifest["end"]:
        entries = {}
        plans = funding = None
    return plans, dict(boundary=boundary, quotes=quotes, before=pre, entries=entries), funding


def test_same_market_prices_and_funding_follow_previous_inventory(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "synchronized"
    models, manifest = group_models(source)
    initialize(output, source, manifest)
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/synchronized.csv").status_code == 404
    first = sample_event(manifest, 7200, 100.0)
    started = commit(output, manifest, models, *first)
    assert started["hours"] == 0 and all(row["fills"] == 1 for row in started["rows"])
    assert commit(output, manifest, models, *first) == started
    funded = sample_event(manifest, 10800, 105.0)
    state = read(output / "rising/paper.json")
    advance(state, output / "rising", "rising", *funded, False)
    atomic_json(output / "rising/paper.json", state)
    result = commit(output, manifest, models, *funded)
    assert result["hours"] == 1 and not result["finished"]
    ended = commit(output, manifest, models, *sample_event(manifest, 14400, 110.0))
    assert ended["hours"] == 2 and ended["finished"]
    long = recompute(output, "rising")
    peer = recompute(output, "same")
    short = recompute(output, "falling")
    assert long["checked_books"] == short["checked_books"] == 1
    assert long["hourly_net"] == peer["hourly_net"]
    assert long["funding"] == pytest.approx(24.5 * 105.0 * 0.001)
    assert long["funding"] == -short["funding"]
    assert short["net_valid"] < 0 < long["net_valid"]
    ledger = read(output / "rising/paper.json")
    assert len(ledger["forecasts"]) == len(ledger["charges"]) == 2
    assert ledger["trades"][0]["book_sha256"] == read(output / "same/paper.json")["trades"][0]["book_sha256"]
    overview, details = compare(output, sorted(models), None, None)
    assert len(overview) == 3 and len(details) == 6 and all(row[5] == 0 for row in overview)
    assert overview[0][-1] == pytest.approx(long["usdt_per_hour"])
    assert read(output / "status.json") == ended
    assert verify(output) == ended
    with TestClient(create_app(tmp_path)) as client:
        response = client.get("/api/synchronized.csv")
        assert response.status_code == 200 and "rising" in response.content.decode("utf-8-sig")
        monthly = client.get("/api/synchronized-hours.csv")
        assert len(monthly.content.decode("utf-8-sig").splitlines()) == 3
        costs = client.get("/api/costs.csv?aligned=true")
        assert len(costs.content.decode("utf-8-sig").splitlines()) == 4
        assert client.get("/api/costs.csv?aligned=true&group=missing").status_code == 404
    tape = output / "events" / "7200" / "market.json"
    changed = read(tape)
    changed["entries"]["AAAUSDT"]["book"]["asks"][0][1] = 101
    atomic_json(tape, changed)
    with pytest.raises(ValueError, match="不一致"):
        verify(output)


def test_simultaneous_run_rejects_stale_or_incomplete_observations(tmp_path):
    models, manifest = group_models(tmp_path / "models")
    plans, market, fees = sample_event(manifest, 7200, 100.0)
    with pytest.raises(ValueError, match="决策时间"):
        validate_events(manifest, dict(plans, issued_ms=7200000), market, fees)
    with pytest.raises(ValueError, match="价格|报价"):
        validate_events(manifest, plans, dict(market, entries={}), fees)
    with pytest.raises(ValueError, match="资金费"):
        validate_events(manifest, plans, market, dict(fees, rows=[]))
    early = deepcopy(market)
    early["entries"]["AAAUSDT"]["book"]["E"] = 7199000
    with pytest.raises(ValueError, match="整点前"):
        validate_events(manifest, plans, early, fees)
    with pytest.raises(ValueError, match="到期"):
        validate_events(manifest, plans, sample_event(manifest, manifest["end"], 100.0)[1], fees)
    init = tmp_path / "trial"
    initialize(init, tmp_path / "models", manifest)
    with pytest.raises(ValueError, match="不一致"):
        initialize(init, tmp_path / "models", dict(manifest, delay=9))
    manifest["versions"]["rising"] = "wrong"
    with pytest.raises(ValueError, match="配置被修改"):
        initialize(tmp_path / "unexpected", tmp_path / "models", manifest)
    assert not book_receipt.location(init / "rising", 7200, "AAAUSDT").exists()


def test_fresh_forward_decisions_replay_and_verified_exports(tmp_path):
    source = tmp_path / "models"
    original, _ = group_models(source)
    store = tmp_path / "run"
    for name in LABELS:
        frozen(source / name / "model.json", dict(original["rising"], experiment=name))
    models, settings = cohorts(source, list(LABELS), 7200, 14400)
    spec = dict(settings, lead=480, delay=5, timeout=90)
    initialize(store, source, spec)
    trial = digest(store / "trial.json")
    out = tmp_path / "forward-review"
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/forward").status_code == 204
        for i, tick in enumerate((7200, 10800, 14400)):
            decision, market, charges = sample_event(spec, tick, 100.0 + i)
            if decision:
                folder = store / "events" / str(tick)
                inspection = dict(
                    inputs={str(tick): "market"},
                    market_cutoff=tick - 3600,
                    breadth=0.90,
                    week_up=True,
                    trigger=True,
                    factors={s: dict(turnover=0.375 if s == PRIMARY else 0.0) for s in CANDIDATES},
                )
                frozen(folder / "inputs.json", inspection)
                decision["targets"][PRIMARY]["weights"]["AAAUSDT"] = -0.125
                decision.update(inputs=digest(folder / "inputs.json"), trial=trial)
                frozen(folder / "decision.json", decision)
                lock = store / "locks" / f"{tick}.json"
                frozen(
                    lock,
                    dict(
                        trial=trial,
                        stamp=tick * 1000 - 32000,
                        decision=digest(folder / "decision.json"),
                        inputs=decision["inputs"],
                    ),
                )
                frozen(
                    store / "witness" / f"{tick}.json",
                    dict(
                        boundary=tick,
                        received=tick * 1000 - 30000,
                        lock=digest(lock),
                        decision=digest(folder / "decision.json"),
                        market="market",
                    ),
                )
            commit(store, spec, models, decision, market, charges)
            publish(store, out)
            snapshot = client.get("/api/forward").json()
            assert snapshot["hours"] == i and snapshot["through"] == tick
            rows = {r["id"]: r for r in snapshot["rows"]}
            assert len(rows) == 18 and rows[PRIMARY]["different"] == i
            if i == 0:
                assert rows[PRIMARY]["pending"] == 1 and rows[PRIMARY]["rate"] is None
            else:
                assert rows[PRIMARY]["overlap"] == 0 and rows[CONTROL]["overlap"] == pytest.approx(1)
                assert rows[PRIMARY]["delta"] < 0 and rows[PRIMARY]["fills"] == 1
                assert rows[PRIMARY]["net"] == pytest.approx(
                    sum(x["pnl"]["AAAUSDT"] for x in read(store / PRIMARY / "paper.json")["hours"])
                )
        assert snapshot["finished"]
        for name in ("ranking.csv", "signals.csv", "periods.csv", "instruments.csv"):
            res = client.get("/api/forward/" + name + "?through=14400")
            assert (
                res.status_code == 200
                and res.content.startswith(b"\xef\xbb\xbf")
                and "attachment" in res.headers["content-disposition"]
            )
        assert client.get("/api/forward/periods.csv?through=10800").status_code == 409
        assert client.get("/api/forward/data.csv").status_code == 404
        (out / "snapshots/14400/periods.csv").write_text("invalid")
        assert client.get("/api/forward/periods.csv").status_code == 503
        receipt = store / "witness/7200.json"
        atomic_json(receipt, dict(read(receipt), received=7200000))
        with pytest.raises(ValueError, match="确认时间"):
            publish(store, out)
