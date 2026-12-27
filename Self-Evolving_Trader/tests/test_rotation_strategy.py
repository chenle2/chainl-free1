from dataclasses import replace

import numpy as np
import pytest
from sim.entry_filter import FlowHistory
from sim.position_overlay import PositionInputs
from sim.holding_filter import InterestHistory
from sim.portfolio_rotation import RiskSignal
from sim.rotation_strategy import MinuteInterest, delivery_policy, guarded_amounts, profile, rotation


def market(n):
    rng = np.random.default_rng(291)
    clock = 3600 * np.arange(960 + n)
    prices = 30.0 * np.exp(rng.normal(0.0, 0.002, (len(clock), 20)).cumsum(0))
    prices[970:, 12] *= 0.5
    symbols = np.zeros((n, 20))
    leaders = np.zeros_like(symbols)
    leaders[0 : min(n, 2), 0] = 2.0
    positions = np.tile([0.1, 0.1, 0.1, 0.1, 0.1, -0.1, -0.1, -0.1, -0.1, -0.1] + [0.0] * 10, (n, 1))
    states = PositionInputs(
        clock[960:] + 7200,
        positions,
        clock,
        prices,
        np.ones_like(prices, dtype=bool),
        symbols,
        leaders,
        symbols,
    )
    cash = np.full((n + 168, 20), 50000.0)
    quantity = cash.copy()
    quantity[:, 7] *= 10
    flow = FlowHistory(clock[-len(cash) :], quantity, quantity * 0.5, cash, cash * 0.5)
    observed = np.full((n + 24, 20), 100000.0)
    prior = InterestHistory(clock[-len(observed) :], np.log(observed))
    minutes = MinuteInterest(
        np.arange(clock[960], clock[-1] + 3600, 300), np.repeat(observed[24:], 12, axis=0)
    )
    return states, flow, prior, minutes


@pytest.mark.parametrize("key", [9, 25, 43, 52, 53])
def test_cohorts_preserve_capital_and_cannot_change_the_past(key):
    data = market(48)
    config = profile(key)
    plan = rotation(*data, config, 0)
    assert not plan.warnings.warning[:10].any()
    assert plan.warnings.warning[10, 12]
    assert plan.rejected[0, 0]
    assert plan.active.sum() == 48 // config.interval
    assert np.all(abs(plan.targets).sum(1) <= 1.0 + 1.0e-9)
    np.testing.assert_allclose(plan.targets.sum(1), plan.raw.sum(1), atol=1.0e-9)
    if key == 9:
        np.testing.assert_array_equal(plan.targets, plan.raw)
    else:
        assert plan.targets[-1, 7] < plan.raw[-1, 7]
    if config.smoothing_hours:
        assert not plan.coverage[:6].any() and plan.coverage[6:].all()
    for end in (1, 6, 7, 11, 27):
        short = rotation(*market(end), config, 0)
        np.testing.assert_allclose(short.targets, plan.targets[:end], atol=1.0e-10, rtol=0.0)
        np.testing.assert_array_equal(short.warnings.warning, plan.warnings.warning[:end])


def test_misaligned_replay_inputs_are_rejected():
    data, flow, prior, samples = market(18)
    cfg = profile(43)
    for invalid in (
        replace(samples, time=samples.time + 300),
        replace(samples, quantity=samples.quantity * 2.0),
    ):
        with pytest.raises(ValueError):
            rotation(data, flow, prior, invalid, cfg, 0)
    with pytest.raises(ValueError):
        rotation(data, flow, prior, samples, cfg, 2)
    with pytest.raises(ValueError):
        profile(-1)


def test_eight_hours_to_expiry_increases_only_the_insufficient_position():
    now = 3600 * 1000
    actual = np.array([292288.0, -150000.0, 0.0])
    requested = np.array([292288.0, -150000.0, -20000.0])
    locked = np.array([False, True, False])
    lots = np.ones(3)
    capacity = np.array([[105000.0, 100000.0], [100000.0, 100000.0], [100000.0, 100000.0]])
    policy = delivery_policy(600, 0.005)
    sig = RiskSignal(np.array([False, False, True]), np.array([0.0, 0.0, 0.4]), np.array([0.0, 0.0, 0.03]))

    def run(left):
        return guarded_amounts(
            now,
            now + left * 3600,
            actual,
            requested,
            locked,
            lots,
            lots,
            capacity,
            np.array([0.014, 0.1, 0.05]),
            10000.0,
            sig,
            policy,
            profile(52).risk,
        )

    first = run(9)
    assert not first.accelerated.any() and first.goal[0] == actual[0]
    final = run(8)
    np.testing.assert_array_equal(final.accelerated, [True, False, False])
    np.testing.assert_array_equal(final.goal, [182680.0, -112500.0, -10000.0])
    np.testing.assert_array_equal(final.limited, [False, False, True])
    np.testing.assert_array_equal(final.delivery.newly_restricted, [True, False, False])
    np.testing.assert_array_equal(run(1).goal, np.zeros(3))
