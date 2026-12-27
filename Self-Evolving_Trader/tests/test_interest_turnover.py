from dataclasses import replace

import numpy as np
import pytest

from sim.interest_turnover import TurnoverPolicy, tilt_shorts, turnover_score
from sim.portfolio_rotation import combine_targets, RiskRule, observe_risk, limit_short
from sim.volume_allocation import match_volume


def sample():
    clock = np.arange(24, dtype=int) * 3600
    counts = np.full((24, 20), 10000.0)
    counts[:, 0] = 50000.0
    counts[:, 2] = 4000.0
    interest = np.log(np.linspace(1000.0, 2000.0, 20))
    plan = np.zeros(20)
    plan[:4] = [-0.20, -0.15, -0.15, -0.10]
    plan[4:6] = [0.2, 0.2]
    options = TurnoverPolicy(24, 16, 0.25, 2.0, 0.75)
    return clock, counts, interest, plan, options


def test_relative_interest_preserves_long_side_and_short_budget():
    clock, v, oi, x, config = sample()
    at = 25 * 3600
    out = tilt_shorts(x, clock, v, oi, at, config)
    assert out.active.all() and abs(out.targets[0] + 0.25) < 1e-10
    assert out.targets[2] > x[2]
    np.testing.assert_array_equal(out.targets[4:], x[4:])
    np.testing.assert_allclose(out.targets[:4].sum(), x[:4].sum())
    factor = np.linspace(1.0, 1000.0, 20)
    other = tilt_shorts(x, clock, v * factor, oi + np.log(factor), at, config)
    np.testing.assert_allclose(other.scores, out.scores, atol=1.0e-12, rtol=0.0)
    np.testing.assert_allclose(other.targets, out.targets, atol=1.0e-12, rtol=0.0)


def test_partial_coverage_aligns_and_missing_assets_remain_unchanged():
    clock, v, oi, x, config = sample()
    at = 25 * 3600
    v[6, 0] = np.nan
    oi[3] = np.nan
    out = tilt_shorts(x, clock, v, oi, at, config)
    assert out.active.sum() == 18
    np.testing.assert_array_equal(out.targets[[0, 3]], x[[0, 3]])
    v[:, 7:10] = 0.0
    other = tilt_shorts(x, clock, v, oi, at, config)
    assert not other.active.any()
    np.testing.assert_array_equal(other.targets, x)


@pytest.mark.parametrize("shift", [-3600, 1, 3600])
def test_require_the_same_information_cutoff(shift):
    t, v, oi, plan, c = sample()
    with pytest.raises(ValueError):
        turnover_score(t + shift, v, oi, 25 * 3600, c)
    with pytest.raises(ValueError):
        tilt_shorts(plan * 2.0, t, v, oi, 25 * 3600, c)
    with pytest.raises(ValueError):
        tilt_shorts(plan, t, v, oi, 25 * 3600, replace(c, strength=-1.0))


def test_rotation_then_short_guard_then_volume_fill():
    t, v, oi, weights, c = sample()
    rows = np.tile(weights, (6, 1))
    w = combine_targets(rows, 6, 2)[-1]
    selected = tilt_shorts(w, t, v, oi, 25 * 3600, c)
    policy = RiskRule(6, 0.25, "opening", 0.05)
    prices = np.full((7, 20), 100.0)
    prices[-1, 0] = 50.0
    rule = observe_risk(t[-7:], prices, 25 * 3600, policy)
    lot = np.full(20, 0.001)
    zero = np.zeros(20)
    target = np.trunc(10000 * selected.targets / prices[-1] / lot) * lot
    limited = limit_short(zero, target, prices[-1], lot, lot, 10000.0, rule, policy)
    assert limited[0] == -10.0 and not rule.warning[1:].any()
    minute = np.broadcast_to(prices[-1, :, None], (20, 15)).copy()
    volume = np.full((20, 15, 2), 2000.0)
    filled, _, _, orders, _ = match_volume(
        zero, limited, lot, lot, np.ones(20), 10000.0, 0.25, 0.01, minute, volume, volume * minute[:, :, None]
    )
    assert filled[0] == -10.0
    np.testing.assert_allclose(filled, orders.sum(1) * lot)
    assert np.sum(abs(filled * prices[-1])) <= 10000.0
