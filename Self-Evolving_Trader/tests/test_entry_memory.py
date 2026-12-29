from __future__ import annotations

import pytest

from sim.entry_memory import ACTIONS, EvidenceRule, learn


def example(stamp, outcome):
    paths = {
        k: {"filled": i in (1, 2), "limit": str(100 + i), "net": float(outcome if i in (1, 2) else 0)}
        for i, k in enumerate(ACTIONS)
    }
    return {
        "id": str(stamp),
        "start": stamp,
        "end": stamp + 10,
        "known": stamp + 11,
        "risk": 1.0,
        "complete": True,
        "paths": paths,
        "context": ["X", 1, "limit", 900, "up"],
    }


def test_single_source_cannot_vote_twice_and_challenge_is_applied_to_later_decisions():
    config = EvidenceRule(0.5, 3, 5, 4)
    seed = example(0, 1)
    near = example(5, 1)
    data = [
        seed,
        seed,
        near,
        example(20, 1),
        example(40, -1),
        example(60, -1),
        example(80, -1),
        example(100, -1),
        example(120, 1),
    ]
    cards, uses = learn(data, config)
    assert len(cards) == 1 and len(uses) == len(data) - 1
    assert uses[1]["reference"] is None
    assert uses[2]["advice"] is None and uses[3]["advice"] == ACTIONS[1]
    assert uses[4]["statusAtDecision"] == "有争议" and uses[4]["advice"] is None
    assert uses[-1]["statusAtDecision"] == "暂停" and uses[-1]["advice"] is None
    assert cards[0]["support"] == 2 and cards[0]["opposed"] == 4
    assert not any(v["applied"] for v in uses)


def test_require_two_distinct_prices_and_no_counterexample():
    rule = EvidenceRule(0.5, 3, 5, 4)
    a = example(0, 1)
    a["paths"][ACTIONS[2]]["limit"] = "101.0"
    b = example(20, 1)
    b["paths"][ACTIONS[3]]["net"] = -0.6
    c = example(40, 0.49)
    cards, _ = learn([a, b, c], rule)
    assert not cards
    d = example(80, 1)
    other = example(100, 1)
    other["context"][3] = 300
    pool, steps = learn([d, other], rule)
    assert len(pool) == 2 and steps[1]["reference"] is None
    with pytest.raises(ValueError, match="冲突"):
        learn([d, example(80, -1)], rule)
    supported, _ = learn([example(i * 20, 0.7) for i in range(6)], rule)
    assert supported[0]["status"] == "强证据"
