from dataclasses import replace

import numpy as np
import pytest

from sim.basket import Panel
from sim.entry_filter import EntrySignals, first_signal
from sim.family_signal import paired_families, request_candidates
from sim.holding_filter import InterestHistory, expansion_rule
from sim.net_rate import RateMarket
from sim.portfolio_rotation import (
    RiskRule,
    combine_targets,
    limit_short,
    observe_risk,
    selected_targets,
)
from sim.volume_allocation import match_volume


def live_ledger():
    time = np.arange(40, dtype=int) * 3600 + 172800
    w = np.tile([0.15, 0.15, 0.1, -0.25, -0.2, -0.15], (len(time), 1))
    w[18:, 0] *= -1
    w[30:, 3] *= -1
    score = np.zeros_like(w)
    score[[6, 12], 0] = -1.0
    score[6, 3] = 1.0
    flow = np.zeros_like(w, dtype=bool)
    flow[0, 1] = True
    conflict = score * np.sign(w) < -0.75
    first, ignored = first_signal(w, flow | conflict, 6)
    history = EntrySignals(
        np.where(ignored, 0.0, w), w, first, ignored, conflict, flow, score, score, score, score, flow
    )
    quantity = np.ones((len(time) + 24, w.shape[1]))
    quantity[30:, 3] *= 1.1
    obs = InterestHistory(np.arange(time[0] - 26 * 3600, time[-1] - 3600, 3600), np.log(quantity))
    return time, history, obs


def test_entry_rejections_and_hold_resets_are_independent():
    time, values, oi = live_ledger()
    paths = selected_targets(time, values, oi, expansion_rule())
    np.testing.assert_array_equal(paths.filtered, values.targets)
    assert paths.filtered[12, 1] == 0 and paths.filtered[13, 1] > 0.1
    assert paths.persistent[6, 0] > 0.0 and paths.persistent[12, 0] == 0.0
    assert paths.persistent[18, 0] < 0.0
    assert paths.expansion[6, 3] == 0.0 and paths.expansion[18, 3] == 0.0 and paths.persistent[6, 3] < 0.0
    assert paths.expansion[30, 3] > 0.0


def test_two_exit_signals_share_a_preceding_cutoff_and_different_exclusions():
    time, signals, oi = live_ledger()
    stamps = np.arange(time[0] - 170 * 3600, time[-1] - 3600, 3600)
    market = np.ones((len(stamps), 6))
    tick = np.ones(6) * 0.001
    panel = Panel(
        tuple("ABCDEF"), stamps, 3600, market, market, market, market, market, market * 0.5, market * 0, tick
    )
    view = RateMarket(panel, market, tick, tick, tick, market > 0)
    interest = np.zeros((len(time) + 24, 6, 6))
    interest[:, :, 0] = oi.log_quantity
    cash = np.stack([market, market * 0.5], axis=2)
    profiles, ongoing, added = paired_families(time, view, interest, cash, signals, 0, 52)
    assert profiles[36].shape == profiles[56].shape == (40, 6)
    assert not np.array_equal(profiles[36], profiles[56]) and not np.array_equal(ongoing, added)
    permitted, omitted = request_candidates(
        panel.symbols, profiles[36][0], [False] * 6, {"D": {"notional": 0.5}}, 23.52
    )
    assert set(permitted) == {"D"} and len(omitted) == 5


@pytest.mark.parametrize("interval", [1, 2, 3, 6])
def test_budget_is_shared_and_new_signals_do_not_change_old_targets(interval):
    clock, values, oi = live_ledger()
    plan = selected_targets(clock, values, oi, expansion_rule()).persistent
    output = combine_targets(plan, 6, interval)
    for size in range(1, len(plan) + 1):
        idx = np.arange(size - 1, -1, -interval)[: 6 // interval]
        expected = np.sum(plan[idx], axis=0) * interval / 6.0
        np.testing.assert_allclose(output[size - 1], expected, rtol=0.0, atol=1.0e-12)
        np.testing.assert_array_equal(output[:size], combine_targets(plan[:size], 6, interval))
    assert np.max(abs(output).sum(axis=1)) <= 1.0 + 1.0e-12
    with pytest.raises(ValueError):
        combine_targets(plan, 6, 4)
    with pytest.raises(ValueError):
        combine_targets(plan * 1.2, 6, 2)


@pytest.mark.parametrize(
    "policy,amount,want",
    [
        ("freeze", 0.0, [-2.0, 0.0, -45.0, 120.0, 0.0]),
        ("opening", 0.05, [-2.0, -25.0, -45.0, 120.0, -25.0]),
        ("rebound", 0.05, [-12.0, -25.0, -45.0, 120.0, -25.0]),
        ("increment", 0.05, [-12.0, -25.0, -45.0, 120.0, -25.0]),
        ("disabled", 0.0, [-90.0, -50.0, -45.0, 120.0, -60.0]),
    ],
)
def test_guard_then_match_by_lots(policy, amount, want):
    config = RiskRule(6, 0.25, policy, amount)
    market = np.tile([60.0, 40.0, 21.0, 60.0, 40.0], (7, 1))
    market[-1] = 20.0
    ticks = np.arange(7) * 3600
    signal = observe_risk(ticks, market, int(ticks[-1]) + 7200, config)
    held = np.array([-2.0, 0.0, -5.0, 15.0, 20.0])
    requested = np.array([-90.0, -50.0, -45.0, 120.0, -60.0])
    price = np.full(5, 20.0)
    units = np.ones(5)
    capped = limit_short(held, requested, price, units, units, 10000.0, signal, config)
    np.testing.assert_array_equal(capped, want)
    candles = np.full((5, 15), 20.0)
    bids = np.full((5, 15, 2), 2000.0)
    executed, _, _, fills, _ = match_volume(
        held, capped, units, units, units, 10000.0, 0.25, 0.01, candles, bids, bids * 20.0
    )
    np.testing.assert_array_equal(executed, held + fills.sum(axis=1))
    np.testing.assert_allclose(executed, capped)
    with pytest.raises(ValueError):
        observe_risk(ticks, market, int(ticks[-1]) + 3600, config)
    with pytest.raises(ValueError):
        limit_short(
            held, requested, price, units, units, 10000.0, replace(signal, warning=~signal.warning), config
        )


def test_existing_large_short_can_be_reduced_or_kept_without_further_increase():
    ticks = np.arange(7) * 3600
    market = np.array([[60.0]] * 6 + [[20.0]])
    rule = RiskRule(6, 0.25, "rebound", 0.05)
    check = observe_risk(ticks, market, 8 * 3600, rule)
    args = [np.array([v]) for v in (-50.0, -80.0, 20.0, 1.0, 1.0)]
    assert limit_short(*args, 10000.0, check, rule)[0] == -12.0
    assert limit_short(*args, 10000.0, check, replace(rule, policy="increment"))[0] == -50.0
