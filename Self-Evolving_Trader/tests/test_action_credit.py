from copy import deepcopy

import pytest

from sim.action_effect import outcome_prior, paired, revised_choice, separate
from sim.trader_cards import revision


def test_a_better_total_cannot_hide_a_worse_reduction():
    options = {"scheduled": {"delta": 0.0}, "defer": {"delta": 5.5}, "focus": {"delta": 4.5}}
    effects = paired(options, "focus")
    assert effects["combined"] == 4.5 and effects["pause"] == 5.5 and effects["cut"] == -1.0
    assert effects["opposite"]
    past = outcome_prior("focus", options)
    examples = [
        dict(candidate="focus", edge=past["full"], pause=past["pause"], incremental=past["additional"])
        for _ in range(4)
    ]
    assert revised_choice("focus", examples[:3], 4) == ("focus", None)
    assert revised_choice("focus", examples, 4)[0] == "defer"
    examples[0].update(pause=-3.0, incremental=4.0)
    examples[1].update(pause=-3.0, incremental=4.0)
    assert revised_choice("focus", examples, 4)[0] == "focus"


def test_revising_a_reason_keeps_the_prior_evidence_and_net_ledger():
    data = dict(
        decision=dict(challenger="focus"),
        counterfactual=dict(
            options={"scheduled": dict(delta=0.0), "focus": dict(delta=-1.0), "defer": dict(delta=-2.5)},
            six_hours=None,
            return_after_one={},
        ),
        after="首段收益",
        status="等待到期",
        lesson="复核",
        result=dict(net=-3.1),
        meta=dict(
            account="group.a",
            model="v",
            plan="issue",
            inputs="snapshot",
            decision_time=3600,
            first_end=7200,
            end_time=7200,
        ),
    )
    old = revision(deepcopy(data), None, 7300000)
    prior = deepcopy(old)
    reviewed = revision(separate(deepcopy(data)), old, 7400000)
    assert reviewed["components"]["options"]["cut"] == 1.5
    assert reviewed["result"] == old["result"] and prior == old
    assert reviewed["versions"][0] == old["versions"][0] and len(reviewed["versions"]) == 2
    assert "拆分" in reviewed["versions"][-1]["reason"]
    assert revision(separate(deepcopy(data)), reviewed, 7600000) == reviewed
    with pytest.raises(ValueError):
        revision(separate(deepcopy(data)), old, 7299999)
