from dataclasses import replace

import numpy as np
import pytest

from sim.entry_filter import FlowHistory, candidate, select_month
from sim.holding_filter import InterestHistory, expansion_rule, reconsider
from sim.position_overlay import PositionInputs


def sample(size, direction):
    rng = np.random.default_rng(910)
    n = 720 + size
    grid = np.arange(n) * 3600
    prices = 90 * np.exp(rng.normal(0.0, 0.003, (n, 10)).cumsum(axis=0))
    original = np.tile([0.15, 0.08, 0.10, 0.09, -0.14, -0.10, -0.10, -0.14, 0.0, 0.0], (size, 1)) * direction
    original[24:, 0] *= -1
    data = np.zeros_like(original)
    accounts = data.copy()
    accounts[6:7, 0] = 2.0 * direction
    accounts[12:13, 0] = 2.0 * direction
    accounts[13:14, 0] = 2.0 * direction
    positions = PositionInputs(
        grid[720:] + 7200, original, grid, prices, np.ones_like(prices, dtype=bool), data, accounts, data
    )
    total = np.full((size + 168, 10), 1.0e5)
    flows = FlowHistory(grid[-size - 168 :], total, 0.5 * total, total, 0.5 * total)
    signals = select_month(positions, flows, candidate())
    quantity = np.zeros((size + 24, 10))
    quantity[30:, 0] = np.log(1.12)
    return positions.decision, signals, InterestHistory(grid[-size - 24 :], quantity)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_hold_until_conflict_and_reenter_only_after_side_changes(sign):
    time, entry, history = sample(48, sign)
    policy = expansion_rule()
    plan = reconsider(time, entry, history, policy)
    assert np.sign(plan.targets[0, 0]) == sign and plan.triggered[6, 0] and plan.excluded[6, 0]
    assert plan.conflict_count[12, 0] == 2 and not plan.triggered[12, 0]
    assert plan.excluded[18, 0] and not plan.opposing[18, 0]
    assert plan.targets[18, 0] == 0 and plan.targets[7, 0] * sign > 0
    assert not plan.excluded[24, 0] and plan.targets[24, 0] * sign < 0
    assert plan.matching_exposure[6, 0] * sign > 0
    for side in [1.0, -1.0]:
        np.testing.assert_allclose(
            np.maximum(0.0, side * plan.targets).sum(1),
            np.maximum(0.0, side * plan.matching_exposure).sum(1),
            atol=1.0e-12,
        )
    assert np.all(abs(plan.matching_exposure) <= abs(entry.targets) + 1.0e-10)
    assert np.all(abs(plan.targets) <= abs(entry.targets) + 1.0e-10)
    consecutive = reconsider(time, entry, history, replace(policy, selection="persistent"))
    assert consecutive.targets[6, 0] * sign > 0 and consecutive.triggered[12, 0]
    assert not consecutive.excluded[13, 0]


def test_missing_open_interest_and_time_alignment():
    time, entry, history = sample(44, 1.0)
    history.log_quantity[30, 0] = np.nan
    policy = expansion_rule()
    plan = reconsider(time, entry, history, policy)
    assert not plan.triggered[6, 0] and plan.triggered[12, 0]
    with pytest.raises(ValueError):
        reconsider(time, entry, replace(history, time=history.time + 3600), policy)
    with pytest.raises(ValueError):
        reconsider(time, entry, replace(history, log_quantity=history.log_quantity[:-1]), policy)
    with pytest.raises(ValueError):
        reconsider(time, entry, history, replace(policy, stride=0))
    with pytest.raises(ValueError):
        reconsider(time, entry, history, replace(policy, increase=-0.05))
    with pytest.raises(ValueError):
        reconsider(time, entry, history, replace(policy, selection="any"))


@pytest.mark.parametrize("size", [1, 6, 7, 12, 14, 19, 24, 25, 38])
def test_all_holding_decisions_are_prefix_invariant(size):
    full_t, full_entry, full_history = sample(48, 1.0)
    t, entry, history = sample(size, 1.0)
    for criteria in [expansion_rule(), replace(expansion_rule(), selection="persistent")]:
        before = reconsider(t, entry, history, criteria)
        after = reconsider(full_t, full_entry, full_history, criteria)
        for name, values in vars(before).items():
            np.testing.assert_allclose(values, getattr(after, name)[:size], atol=1.0e-10, rtol=0.0)
