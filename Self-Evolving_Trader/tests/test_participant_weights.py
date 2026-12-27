from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from sim import paper
from sim.participant_weights import compose, priorities
from sim.rate_live import set_budget


@pytest.mark.parametrize("include_large", [False, True])
def test_participant_stability_and_permitted_contracts(include_large):
    symbols = [f"X{i}USDT" for i in range(20)]
    obs = {
        k: dict(large=np.exp((i - 10) / 8.0), accounts=np.exp((i - 10) / 16.0)) for i, k in enumerate(symbols)
    }
    empty = dict.fromkeys(symbols, 0.0)
    initial = compose(symbols, obs, include_large, empty, 0.25)
    assert compose(symbols, obs, include_large, empty, 0.0) == initial
    sign = 1 if include_large else -1
    assert [initial[k] for k in symbols] == [-0.125 * sign] * 4 + [0.0] * 12 + [0.125 * sign] * 4
    rotated = deepcopy(obs)
    for i in (3, 15):
        a, b = symbols[i : i + 2]
        rotated[a], rotated[b] = rotated[b], rotated[a]
    turn = compose(symbols, rotated, include_large, initial, 0.0)
    assert sum(turn[k] != initial[k] for k in symbols) == 4
    buffered = compose(symbols, rotated, include_large, initial, 0.25)
    assert buffered == initial
    costs = dict(spread=4.0, slippage=1.0, commission=5.0)
    model = dict(
        capital=10000.0, scenario=dict(notional=10000.0, costs=costs), spec=dict(kind="rate", symbols=symbols)
    )
    account = paper.new_account(model, "test", 3600)
    prices = {s: (100.0, 99.99, 100.01) for s in symbols}
    paper.record_hour(account, 3600, prices, books={})
    signal = dict(
        allocation=dict(
            rate=True, due=True, weights=initial, threshold=0.005, volume=dict.fromkeys(symbols, 10000000.0)
        )
    )
    set_budget(account, signal, prices)
    plan = signal["allocation"]
    assert sum(abs(z) for z in plan["weights"].values()) == pytest.approx(0.98)
    for s in symbols:
        order = paper.managed_fill(
            account["positions"][s],
            s,
            plan,
            dict(bids=[[99.99, 20.0]], asks=[[100.01, 20.0]]),
            dict(step=0.01, minimum=0.01, notional=5.0),
            10000.0,
            costs,
            3600500,
        )
        if order:
            account["trades"].append(order)
    assert len(account["trades"]) == 8
    assert sum(item["quantity"] for item in account["trades"]) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="名单"):
        compose(symbols, obs, include_large, {}, 0.25)


def test_ambiguous_or_nonfinite_rankings_stay_unallocated_or_fail():
    equal = np.ones(20)
    cash = np.zeros(20)
    np.testing.assert_array_equal(priorities(equal, equal, True, cash, 0.25), cash)
    with pytest.raises(ValueError, match="有效"):
        priorities(equal, equal * np.nan, True, cash, 0.25)
    with pytest.raises(ValueError, match="上一轮"):
        priorities(equal, equal, False, equal, 0.25)
    with pytest.raises(ValueError, match="保留幅度"):
        priorities(equal, equal, False, cash, -0.25)
