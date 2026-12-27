from dataclasses import replace

import numpy as np
import pytest

from sim.entry_filter import FlowHistory, candidate, select_month
from sim.exit_capacity import estimate_capacity, exit_rule, exit_targets
from sim.position_overlay import PositionInputs
from sim.volume_allocation import match_volume


def market(length):
    rng = np.random.default_rng(91285)
    steps = np.arange(720 + length) * 3600
    prices = 100.0 * np.exp(rng.normal(0.0, 0.003, (720 + length, 10)).cumsum(0))
    plan = np.tile([0.15, 0.1, 0.15, 0.08, -0.1, -0.15, -0.15, -0.1, 0.0, 0.0], (length, 1))
    plan[12:, 0] *= -1
    ratios = np.zeros_like(plan)
    leaders = ratios.copy()
    leaders[0, 0] = 2.0
    inputs = PositionInputs(
        steps[720:] + 7200, plan, steps, prices, np.ones_like(prices, dtype=bool), ratios, leaders, ratios
    )
    t = steps[-168 - length :]
    total = np.full((len(t), 10), 10000.0)
    total[:, 3] = np.nan
    volume = np.full((len(t), 10), 100.0)
    buy = volume * 0.5
    spot_buy = total * 0.5
    buy[145:169, 1] = 35.0
    spot_buy[145:169, 1] = 3500.0
    buy[169:, 1] = 85.0
    spot_buy[169:, 1] = 8500.0
    buy[:, 3] = 10.0
    return inputs, FlowHistory(t, volume, buy, total, spot_buy)


def test_new_entry_conflict_lasts_only_for_that_side_and_phase():
    features, flow = market(48)
    rules = candidate()
    decision = select_month(features, flow, rules)
    assert decision.first[0, 0] and decision.position_warning[0, 0]
    assert not decision.position_warning[6, 0]
    assert decision.blocked[6, 0] and decision.targets[6, 0] == 0.0
    assert decision.targets[1, 0] > 0.0
    assert decision.first[12, 0] and decision.targets[12, 0] < 0.0
    assert decision.pressure_warning[0, 1] and not decision.pressure_warning[6, 1]
    assert decision.targets[0, 1] == decision.targets[6, 1] == 0.0
    assert not decision.pressure_warning[:, 3].any() and np.isnan(decision.spot_flow[:, 3]).all()
    assert np.all(abs(decision.targets).sum(1) <= 1.0 + 1.0e-8)
    assert abs(decision.targets).max() <= rules.overlay.asset_limit + 1.0e-8
    assert np.all(abs(decision.targets) <= abs(decision.without_filter) + 1.0e-12)


def test_filter_does_not_use_following_observations():
    data, volume = market(90)
    rules = candidate()
    for n in [1, 12, 53]:
        small = replace(
            data,
            decision=data.decision[:n],
            original=data.original[:n],
            candles=data.candles[: 720 + n],
            closes=data.closes[: 720 + n],
            live=data.live[: 720 + n],
            position_log_ratio=data.position_log_ratio[:n],
            leader_log_ratio=data.leader_log_ratio[:n],
            market_log_ratio=data.market_log_ratio[:n],
        )
        cut = FlowHistory(*[x[: 168 + n] for x in vars(volume).values()])
        result = select_month(small, cut, rules)
        full = select_month(data, volume, rules)
        np.testing.assert_allclose(result.targets, full.targets[:n], atol=1.0e-10, rtol=0.0)
        np.testing.assert_array_equal(result.blocked, full.blocked[:n])
    with pytest.raises(ValueError):
        select_month(data, replace(volume, time=volume.time + 3600), rules)
    with pytest.raises(ValueError):
        select_month(data, replace(volume, futures_buy=volume.futures_total + 1.0), rules)
    with pytest.raises(ValueError):
        select_month(data, volume, replace(rules, position_cutoff=-0.2))


def test_side_capacity_and_irreversible_unwind():
    rules = exit_rule(180, 0.01)
    decision = 3600 * 200
    clock = np.arange(decision - 169 * 3600, decision - 3600, 60)
    order_volume = np.zeros((len(clock), 3, 2))
    window = order_volume.reshape(168, 60, 3, 2)
    window[:, 3:18, :, 0] = 19.0
    window[:, 3:18, :, 1] = 75.0
    window[:, :3, :, :] = 1.0e5
    step = np.full(3, 0.1)
    cap = estimate_capacity(clock, order_volume, decision, step, rules)
    np.testing.assert_allclose(cap, [[1.5, 10.5]] * 3)
    old = np.array([12.0, -12.0, 0.0])
    prior = np.zeros(3, dtype=bool)
    end = decision + 12 * 3600
    plan = exit_targets(decision, end, old, np.array([14.0, -12.0, 14.0]), prior, step, step, cap, rules)
    np.testing.assert_allclose(plan.target, [10.0, -12.0, 0.0])
    np.testing.assert_array_equal(plan.newly_restricted, [True, False, True])
    assert not prior.any()
    liquid = cap * 100.0
    next_plan = exit_targets(
        decision + 3600,
        end,
        plan.target,
        np.array([16.0, -12.0, 16.0]),
        plan.restricted,
        step,
        step,
        liquid,
        rules,
    )
    assert next_plan.target[0] < 10.0 and next_plan.target[2] == 0.0
    assert not next_plan.newly_restricted.any()
    assert next_plan.restricted[0]
    with pytest.raises(ValueError):
        estimate_capacity(clock + 60, order_volume, decision, step, rules)


def test_capacity_bound_exit_rounds_and_executes_under_volume_constraint():
    rules = exit_rule(600, 0.01)
    end = 3600 * 240
    old = np.array([12.0, -18.0])
    sizes = np.array([0.1, 0.1])
    room = np.full((2, 2), 1000.0)
    flags = np.zeros(2, dtype=bool)
    for remaining in range(6, 0, -1):
        planned = exit_targets(end - remaining * 3600, end, old, old, flags, sizes, sizes, room, rules)
        prices = np.full((2, 15), 10.0)
        quantity = np.full((2, 15, 2), 100.0)
        final, avg, last, delta, _ = match_volume(
            old,
            planned.target,
            sizes,
            sizes,
            np.ones(2),
            10000.0,
            0.25,
            rules.participation,
            prices,
            quantity,
            quantity * 10.0,
        )
        assert (abs(final) <= abs(old)).all()
        assert np.all(abs(delta) * sizes[:, None] <= quantity[:, :, 0] * 0.01 + 1.0e-10)
        assert (last >= 0).all() and np.isfinite(avg).all()
        old = final
        flags = planned.restricted
    np.testing.assert_array_equal(old, np.zeros(2))
    with pytest.raises(ValueError):
        exit_targets(end - 3600, end, np.full(2, 0.35), old, flags, sizes, sizes, room, rules)
