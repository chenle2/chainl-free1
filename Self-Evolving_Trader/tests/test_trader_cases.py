from dataclasses import replace
from copy import deepcopy

import pytest

from sim.cards import load_cards
from sim.trader_view import prepare, input_packet, decision, known_positions
from sim.trader_plans import ledger, related
from sim.trader_outcomes import adjust, path_report
from sim.trader_cards import publish_cards, revision
from sim.trader_recovery import restore_target
from sim.trader_reentry import restore
from sim.group_ledger import frozen
from sim.regime_observation import digest
from sim.trader_plans import pending_allocation, signals_for


def case():
    symbols = ["BTCUSDT", *(f"PAIR{i}USDT" for i in range(19))]
    time = 360000
    before = time - 3600
    view = dict(
        symbols=symbols,
        regime="下跌 · 高波动",
        slot=3,
        trend=-1.5,
        impulse=-1.6,
        asof=before,
        close=[100.0] * 20,
        risk=[0.025] * 20,
        relative=[0.0] * 20,
        imbalance=[-0.1] * 20,
        volatility_ratio=1.5,
        flow=-0.08,
        breadth=0.2,
        factors=dict(breadth_6=-0.3),
        funding_by_symbol=[0.1] * 20,
        activity=[0.2] * 20,
        metrics=[[None] * 4 for _ in symbols],
        external=0,
    )
    costs = dict(commission=5, spread=4, slippage=1)
    forecast = dict(
        boundary=time, input_end=before, allocation=dict(weights=dict.fromkeys(symbols, 0.05), due=True)
    )
    packet = input_packet(forecast, True, 10000.0, time - 600, "原始决策")
    orders = [dict(symbol=s, quantity=5.0, ts=(time - 3600) * 1000) for s in symbols]
    orders.append(dict(symbol=symbols[0], quantity=-5.0, ts=time * 1000))
    positions, count = known_positions(orders, symbols, packet["issued"])
    assert count == 20 and positions[symbols[0]] == 5.0
    return prepare("original.a", "id", packet, positions, count, view, "liquid", costs), costs


def test_available_experience_is_time_ordered_and_can_reject_a_bad_hypothesis(tmp_path):
    scene, _ = case()
    answer = decision(scene, [])
    assert answer["choice"] == "half"
    library = []
    for i in range(5):
        start = 3600 + i * 6 * 3600
        card = dict(
            card_id=str(i),
            cycle=scene.cycle,
            category=answer["category"],
            decision=dict(initial="half"),
            result=dict(net=15),
            counterfactual=dict(options={"half": dict(delta=-3.0)}),
            meta=dict(
                account=scene.uid,
                decision_time=start,
                first_end=start + 3600,
                end_time=start + 6 * 3600,
                model=scene.model,
                inputs="c",
                plan="x",
            ),
            market_context=answer["scene"],
            status="两个时段均恶化",
            after="已观察六小时",
        )
        stamp = (scene.issued + 1) * 1000 if i == 4 else (start + 7 * 3600) * 1000
        library.append(revision(card, None, stamp))
    report = publish_cards(tmp_path, library, scene.stamp, scene.stamp * 1000)
    assert len(load_cards(scene.cycle, directory=tmp_path / report["collection"])) == 5
    current = ledger(tmp_path)
    examples = related(scene, current, scene.issued * 1000, 6)
    assert len(examples) == 4 and all(v["card_id"] != "4" for v in examples)
    revised = decision(scene, examples)
    assert revised["choice"] == "scheduled" and revised["revision"]
    assert not related(replace(scene, model="other"), current, scene.issued * 1000, 6)
    with pytest.raises(ValueError):
        decision(scene, [dict(examples[0], end=scene.stamp)])
    change = deepcopy(library[0])
    change["result"]["net"] = 0
    with pytest.raises(ValueError):
        revision(change, library[0], scene.stamp * 1000)


def test_liquidation_and_restoration_take_both_sides_of_actual_orderbook():
    scene, cost = case()
    tick = scene.stamp
    coin = "BTCUSDT"
    state = {coin: 4.0}
    rule = dict(step=0.01, minimum=0.01, notional=5.0)
    quote = dict(E=tick * 1000 + 4500, bids=[[99.8, 1.0], [99.7, 9.0]], asks=[[100.2, 1.0], [100.3, 9.0]])
    entries = {coin: dict(boundary=tick, time=tick * 1000 + 5000, symbol=coin, book=quote, rules=rule)}
    half = adjust(state, "half", [], entries, cost, None, tick)
    assert half[0][coin] == 2.0 and half[1] < 0 and half[2] > 0
    recovered = restore(half[0], state, entries, cost, None, tick, 10000.0)
    assert recovered[2] == 1 and recovered[0] - half[1] < -1.0
    assert restore(half[0], state, entries, cost, None, tick, 300.0) is None
    assert adjust(state, "exit", [], {}, cost, None, tick) is None
    assert adjust({coin: 0.0}, "half", [], {}, cost, None, tick) is None
    weights, blocked = restore_target(
        state,
        10000.0,
        dict(volume={coin: 80000.0}, reinvest=False, capital=10000.0),
        dict(quotes={coin: [100.0, 99.8, 100.2]}),
    )
    assert weights[coin] == pytest.approx(200 / 9800) and blocked[coin] == 200.0
    result = path_report([-5.0, 3.0], 12.0, 0.5, 3, 5.0, 0.0)
    assert result["drawdown"] == 5.0 and result["delta"] == -9.0 and result["foregone"] == 9.0


def test_pending_uses_the_original_signed_allocation_before_settlement(tmp_path):
    stamp = 360000
    name = "adaptive-direction-blend-volatility"
    aligned = tmp_path / "synchronized"
    account = tmp_path / "research" / "adaptive" / name
    source = aligned / "events" / str(stamp) / "decision.json"
    frozen(source, dict(boundary=stamp, issued_ms=stamp * 1000 - 470000))
    version = "locked-model"
    strategy = dict(rate=True, weights={"BTCUSDT": 0.25}, due=True)
    plan = dict(
        boundary=stamp, input_end=stamp - 3600, issued_ms=stamp * 1000 - 375000, targets={name: strategy}
    )
    archive = tmp_path / "share-forecasts" / f"{stamp}.json"
    frozen(archive, dict(signal=plan, model={name: version}, source=digest(source)))
    observed = stamp * 1000 - 85000
    state = dict(model=version, pending=None)
    waiting = pending_allocation(tmp_path, aligned, account, state, stamp, observed)
    used, kind = signals_for(account, waiting, {"boundary": stamp}, True)
    assert kind == "原始决策" and used["allocation"] == strategy
    assert used["issued"] == stamp - 375 and state["pending"] is None
    with pytest.raises(ValueError):
        pending_allocation(tmp_path, aligned, account, state, stamp, plan["issued_ms"] - 1)
    with pytest.raises(ValueError):
        pending_allocation(tmp_path, aligned, account, dict(model="different"), stamp, observed)
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError):
        pending_allocation(tmp_path, aligned, account, state, stamp, observed)
