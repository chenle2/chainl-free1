from copy import deepcopy

import pytest

from sim.group_ledger import frozen, read
from sim.risk_evidence import explain_risk, risk_context
from sim.trader_plans import plan_for


def observed(root, direction, prospective):
    at = 360000
    first = at - 3600
    names = ["AUSDT", "BUSDT", "CUSDT", "DUSDT", "EUSDT", "FUSDT", *(f"P{k}USDT" for k in range(14))]
    view = dict(
        symbols=names,
        asof=first,
        regime="震荡 · 常态波动",
        slot=1,
        trend=-0.3,
        impulse=0.2,
        close=[100.0] * 20,
        risk=[0.001] * 5 + [0.12] * 15,
        relative=[direction * r for r in [-1.22, -1.1, -0.43, -0.85, -2.0, 0.4] + [0.0] * 14],
        imbalance=[
            direction * r for r in [-0.0249927920742, -0.0416215, 0.03, -0.025, -0.2, 0.14] + [0.0] * 14
        ],
        funding_by_symbol=[direction * r for r in [5.431, 5.915, 5.01, 5.0, 7.0, 0.0] + [0.0] * 14],
        metrics=[[2.0, -3.2, 1.1, -0.64]] + [[None] * 4 for _ in range(19)],
        activity=[-0.7642] * 20,
        volatility_ratio=1.0,
        flow=0.01,
        breadth=0.55,
        factors={"breadth_6": 0.05},
        external=0,
    )
    forecast = dict(
        input_end=first,
        issued_ms=at * 1000 - 5000,
        boundary=at,
        targets=dict(case=dict(requested=dict.fromkeys(names, 0.05 * direction), scheduled=True)),
    )
    frozen(root / "events" / str(at) / "decision.json", forecast)
    model = dict(
        capital=10000.0,
        spec=dict(kind="rate", symbols=names),
        scenario=dict(notional=500.0, costs=dict(spread=4, slippage=1, commission=5)),
    )
    fills = [
        dict(symbol=s, quantity=q * direction, ts=first * 1000) for s, q in zip(names[:6], [5, 5, 5, 5, 4, 8])
    ]
    fills.append(dict(symbol=names[0], quantity=-5 * direction, ts=at * 1000 - 1000))
    state = dict(model="model", trades=fills)
    stamp = dict(boundary=at, universes=dict(liquid=view))
    packet = plan_for("test.case", root / "case", state, model, stamp, {}, at * 1000 - 2000, prospective, 6)
    f = root / "record.json"
    frozen(f, packet)
    return read(f)


@pytest.mark.parametrize("direction", [1, -1])
def test_signed_risk_uses_each_affected_position_and_unrounded_values(tmp_path, direction):
    entry = observed(tmp_path, direction, True)
    assert entry["choice"] == "focus"
    assert entry["scene"]["largest"] == "FUSDT"
    records = risk_context(entry)["contract_risks"]
    assert [r["symbol"] for r in records] == ["AUSDT", "BUSDT", "CUSDT"]
    assert [(r["flow_trigger"], r["funding_trigger"]) for r in records] == [
        (False, True),
        (True, True),
        (False, True),
    ]
    assert records[0]["weight"] == 0.05 * direction
    assert records[1]["open_interest_change"] is None
    statement = explain_risk(records)
    assert "FUSDT" not in statement and "2.4993%" in statement
    assert "持仓量变化缺少记录" in statement and "触发主动成交和资金费条件" in statement
    assert ("多头仓位" if direction > 0 else "空头仓位") in statement


def test_immutable_review_excludes_new_fields_and_rejects_relabeling(tmp_path):
    past = observed(tmp_path / "history", 1, False)
    current = observed(tmp_path / "today", 1, True)
    assert risk_context(past) == {}
    common = deepcopy(current)
    del common["contract_risks"]
    assert common == past
    altered = deepcopy(current)
    altered["contract_risks"][0]["flow_trigger"] = True
    with pytest.raises(ValueError, match="触发条件"):
        risk_context(altered)
    current["contract_risks"][0]["symbol"] = "FUSDT"
    with pytest.raises(ValueError, match="事前合约"):
        risk_context(current)
