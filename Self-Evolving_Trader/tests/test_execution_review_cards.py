from copy import deepcopy

import pytest

from microstructure.watch import atomic_json
from sim.advice_review import evidence, compile_actions
from sim.marginal_depth import compare_symbol
from sim.regime_observation import digest


def test_same_marginal_price_when_the_close_size_exceeds_top_depth():
    original = {"XYZ": dict(bids=[[100.0, 10.0], [99.0, 100.0]], asks=[[101.0, 100.0]])}
    prior = dict(bids=[[99.0, 100.0]], asks=[[100.0, 100.0]])
    fees = dict(commission=5.0, slippage=1.0, spread=4.0)
    cash = 12.0 * 99.0 * (1.0 - 0.0001) * (1.0 - 0.0005)
    effect = compare_symbol("XYZ", 24.0, 12.0, cash, fees, prior, original)
    assert effect["capacity"] == 10.0
    assert effect["later"] == pytest.approx(effect["earlier"])
    assert effect["increment"] == pytest.approx(0.0)
    assert effect["timing"] < 0 and effect["execution"] > 0
    with pytest.raises(ValueError):
        compare_symbol("XYZ", 24.0, 25.0, cash, fees, prior, original)


def test_partial_maturity_and_prior_approval_of_trading_plans(tmp_path):
    live = tmp_path / "live"
    start = 3600
    at = start + 3600
    original = dict(net=-8.0, fees=0.5, delta=0.0, change_loss=0.0, foregone=0.0)
    alternative = dict(net=2.0, fees=1.0, delta=10.0, change_loss=8.0, foregone=-2.0)
    case = dict(
        meta=dict(
            account="group.a",
            decision_time=start,
            first_end=at,
            source="事前记录",
            data_until=0,
            issued_ms=3500123,
        ),
        category="逆向扩散",
        decision=dict(choice="half", references=["a"], revision=None),
        counterfactual=dict(
            options=dict(scheduled=original, half=alternative), six_hours=None, return_after_one={}
        ),
    )
    for folder in ("experience", "proposals", "case-audits"):
        (live / folder).mkdir(parents=True, exist_ok=True)
    request = live / "proposals/3600.json"
    atomic_json(request, dict(plans={"group.a": dict(choice="half")}))
    receipt = live / "case-audits/3600.json"
    atomic_json(receipt, dict(verified_ms=3550000, snapshot=digest(request), accounts=1))
    atomic_json(live / "experience/group.a.json", dict(through=at, cards=[case]))
    result = compile_actions(live, at)
    assert result["changed_initial"]["average"] == 10.0
    assert result["changed_initial"]["loss"] == 8.0
    assert result["changed_full"] == dict(samples=0, pending=1)
    assert result["history"][0]["references"] == 1
    edited = deepcopy(case)
    edited["meta"]["source"] = "历史重演"
    with pytest.raises(ValueError):
        evidence(edited)
    atomic_json(request, dict(plans={"group.a": dict(choice="exit")}))
    with pytest.raises(ValueError):
        compile_actions(live, at)
