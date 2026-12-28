import json
from decimal import Decimal
import pytest
from sim.feedback import Window, signal_effect, from_wallet, agreement
from sim.demo_feedback import session
from sim.group_ledger import frozen


def test_timing_missing_and_changed_opinion(tmp_path):
    events = [
        Window(0, 3600, -0.08, 0.10, 0.0, 1, 5.0, True, "计入手续费后转亏", 3640),
        Window(3600, 7200, 0.0, 0.0, 0.0, 0, 0.0, False, "资料未齐", 7210),
        Window(7200, 10800, 1.0, 0.0, 0.0, 0, 0.0, True, "扣费后盈利", 10810),
    ]
    fixture = tmp_path / "ledger.json"
    frozen(fixture, [x.__dict__ for x in events])
    bars = {row["start"]: Window(**row) for row in json.loads(fixture.read_bytes())}
    assert signal_effect(bars, 3600, 1, 3600, 3639) is None
    assert signal_effect(bars, 10800, 3, 3600, 10810) is None
    prior = signal_effect(bars, 3600, 1, 3600, 3640)
    assert prior["factor"] == "计入手续费后转亏"
    positive = signal_effect(bars, 10800, 1, 3600, 10810)
    with pytest.raises(ValueError):
        signal_effect(bars, 10800, 1, 3600, 10800 - 1)
    votes = {"first": [("a", 1, prior), ("b", 1, prior)], "second": [("c", -1, positive)]}
    signal = agreement(votes, 1, 2)
    assert signal["reduced"] and signal["called"] == 2 and signal["same"][0][-1] == 1
    assert not agreement(votes, -1, 2)["reduced"]


def test_hour_charges_and_pending_fills():
    wallet = dict(
        first=0,
        charges=[dict(time=0, amounts={"X": 0.01})],
        trades=[
            dict(ts=1000, symbol="X", quantity=1, price=5, fee=0.01),
            dict(ts=3600000, symbol="X", quantity=-1, price=5.7, fee=0.012),
        ],
        forecasts=[dict(boundary=0, input_end=-3600, issued=-200, side={"X": 1})],
        hours=[
            dict(start=0, end=3600, pnl={"X": -0.005}, invalid=False),
            dict(start=3600, end=7200, pnl={}, invalid=True),
        ],
    )
    segments, rows, pending = from_wallet(wallet, 3600, 3610)
    assert len(pending) == 1 and len(rows) == 1 and rows[0][-2:] == [1, 1]
    assert segments[0].fees == 0.01 and segments[0].funding == 0.01
    all_rows, _, rest = from_wallet(wallet, 7200, 7210)
    assert not rest and not all_rows[3600].valid and all_rows[3600].outcome() == "待核对"


def test_include_checks_in_account_without_using_them_as_signal():
    fills = [
        dict(
            side="BUY",
            start=1000,
            end=1000,
            filled="43",
            quote="5.3234",
            price="0.1238",
            fee="0.0026617",
            pnl="0",
        ),
        dict(
            side="SELL",
            start=2050,
            end=2050,
            filled="43",
            quote="5.3191",
            price="0.1237",
            fee="0.00265955",
            pnl="-0.0043",
        ),
    ]
    events = [
        dict(kind="入场意向", time=899, name="ENAUSDT", slot=0, side="BUY", status=dict(ask="0.1238")),
        dict(kind="发出", time=900, intent={"type": "LIMIT"}),
        dict(
            kind="已结算",
            time=2250,
            reason="主动退出",
            name="ENAUSDT",
            fills=fills,
            net="-0.00962125",
            pnl="-0.0043",
            fee="0.00532125",
            funding="0",
            duration=1050,
            purpose="流程",
        ),
    ]
    outcome = session(events, 80, 3600900, {3600})
    assert Decimal(str(outcome["net"])) == Decimal("-0.00962125")
    assert (
        outcome["perHour"] == outcome["net"]
        and outcome["contributions"]["信号"] == 0
        and outcome["contributions"]["流程"] == outcome["net"]
    )
    assert outcome["nav"] == 80.0 + outcome["net"]
    with pytest.raises(ValueError):
        session(events, 80, 3600900, {0})
    fills[1]["price"] = "0.125"
    with pytest.raises(ValueError):
        session(events, 80, 3600900, {3600})
