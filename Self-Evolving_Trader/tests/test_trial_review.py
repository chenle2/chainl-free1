from __future__ import annotations

import pytest

from sim.trial_review import classes, evidence, split_leg


def test_one_shared_action_only_contributes_once_after_maturity():
    leg = {"symbol": "X", "entries": {"qty": "3", "side": -1, "entry": "1.5"}}
    rows = {"原版": {"valid": True, "net": -0.2, "legs": {"X": leg}}}
    rows.update({name: {"valid": True, "net": 0, "legs": {}} for name in ("仅反向", "仅交集", "反向与交集")})
    incomplete = classes(rows, "原版", False)
    assert len(incomplete) == 2 and all(g["attributed"] is None for g in incomplete)
    done = classes(rows, "原版", True)
    assert sum(g["attributed"] or 0 for g in done) == pytest.approx(0.2)
    rows["仅交集"]["net"] += 0.01
    with pytest.raises(ValueError, match="相同成交"):
        classes(rows, "原版", True)


def test_unpriced_control_does_not_hide_a_settled_comparison():
    result = classes(
        {"原版": {"valid": False, "net": None}, "分组": {"valid": True, "net": 0.0, "legs": {}}}, "原版", True
    )
    assert result[0]["net"] is None
    assert result[1]["net"] == 0.0 and result[1]["increment"] is None
    assert not any(r["matured"] for r in result)


def test_early_explanation_is_reevaluated_at_target_time():
    sample = {
        "start": 50,
        "target": {"原版": ["X"]},
        "legs": {"X": {"net": -0.1, "reason": "持有期间价格不利"}},
    }
    waiting = evidence(sample, None)
    assert waiting["maturedAt"] is None and waiting["observations"][0]["reversed"] is None
    final = {
        **sample,
        "legs": {"X": {"net": 0.2, "reason": "扣费后盈利"}},
        "available": 4000000,
        "closed": True,
        "results": [],
    }
    verdict = evidence(sample, final)
    assert verdict["observations"][0]["reversed"]
    assert verdict["observations"][0]["laterChange"] == pytest.approx(0.3)


def test_spread_and_movement_reconcile_at_exit():
    first = {
        "timely": True,
        "received": 500,
        "event": 480,
        "opened": 420,
        "book": {"bids": [[99, 1]], "asks": [[101, 1]]},
    }
    last = {"timely": True, "received": 120000, "book": {"bids": [[96, 1]], "asks": [[98, 1]]}}
    leg = {
        "symbol": "X",
        "entries": {"side": -1, "entry": "99", "qty": "1", "spread_bps": "200", "reference": "100"},
        "exits": [{"price": 98.0, "qty": 1, "time": 120000, "reason": "到期"}],
        "firstMinuteUnclear": False,
        "maximum": 1.1,
        "minimum": -1.5,
        "gross": 1.0,
        "fee": 0.1,
        "net": 0.88,
        "funding": 0.02,
    }
    result = split_leg(leg, first, last, {})
    assert result["movement"] == 3.0 and result["arrivalCost"] == result["departureCost"] == 1.0
    assert result["ageMs"] == 20 and result["roundTripMs"] == 80
    leg["net"] = 0.9
    with pytest.raises(ValueError, match="成本未核平"):
        split_leg(leg, first, last, {})
