import pytest

from sim.group_ledger import frozen
from sim.retained_positions import path_for


def exercise(folder, later):
    begin = 36000
    stop = begin + 10800
    state = folder / "primary" / "account"
    live = folder / "live"
    uid = "original.test"
    name = "SAMPLEUSDT"
    settings = dict(start=begin, end=stop, controls={uid: [name]}, capital=10000.0)
    plans = {}
    charges = {}
    review = []
    forecast = []
    for i in range(4):
        when = begin + 3600 * i
        quote = dict(
            bids=[[99.99, 200]], asks=[[100.01, 200]], E=when * 1000 - 1500, received=when * 1000 - 1450
        )
        frozen(state.parent / "depth" / f"{when}.json", {name: quote})
        fill = dict(
            book=dict(quote, E=when * 1000 + 9000),
            time=when * 1000 + 9800,
            boundary=when,
            symbol=name,
            rules=dict(step=1.0, minimum=1.0, notional=5.0),
        )
        frozen(live / "post-depth" / f"{when}.json", dict(boundary=when, entries={name: fill}))
        forecast.append(dict(boundary=when))
        target = i < 2
        plans[when] = {
            uid: dict(
                choice="focus" if target else "scheduled",
                scene=dict(model="stable", scope="price", vulnerable=[name] if target else []),
            )
        }
        charges[str(when)] = []
        if i < 3:
            review.append(dict(start=when, end=when + 3600, net=0.0))
    trades = [dict(ts=(begin - 3600) * 1000, symbol=name, quantity=10.0)]
    if later:
        trades.append(dict(ts=begin * 1000 + 30000, symbol=name, quantity=2.0))
    costs = dict(spread=4.0, slippage=1.0, commission=5.0)
    account = dict(
        model="stable",
        scenario=dict(costs=costs),
        positions={name: dict(qty=10.0)},
        forecasts=forecast,
        trades=trades,
    )
    return path_for(
        uid,
        state,
        account,
        live,
        folder / "aligned",
        settings,
        review,
        plans,
        charges,
        stop,
    )


def test_repeated_intent_preserves_half_and_pays_to_restore(tmp_path):
    r = exercise(tmp_path, False)
    assert r["status"] == "已完成"
    assert r["hours"] == 3 and r["completed"] == 2
    assert r["positions"] == {}
    assert [x["quantity"] for x in r["fills"]] == [-5.0, 5.0]
    assert [x["orders"] for x in r["events"]] == [1, 0, 1]
    assert r["stable"] == 1 and r["limited"] == 0
    assert r["trace"][1]["change"] == pytest.approx(0.0)
    assert r["edge"] < -r["fees"] < 0.0


def test_late_baseline_fill_never_uses_an_earlier_comparison_quote(tmp_path):
    r = exercise(tmp_path, True)
    assert r["hours"] == 0 and not r["fills"]
    assert "晚于" in r["status"]
