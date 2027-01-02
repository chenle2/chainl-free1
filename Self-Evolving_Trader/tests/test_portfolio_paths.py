from __future__ import annotations

import numpy as np
import pytest

from sim.adaptive_election import best_for_group, consensus, daily_proxy, schedule
from sim.conditional_fills import run_session
from sim.risk_paths import (
    Route,
    calendar,
    candidate_windows,
    expand_intents,
    extend_route,
    replay,
    summary,
)


def records(n):
    t = 1672588800 + np.arange(n * 24) * 3600
    lots = np.array([[[1.0], [1.0], [5.0]]])
    rates = np.zeros((len(t), 1, 7))
    rates[:, :, 4] = 0.001
    prices = np.full((len(t), 60, 1, 5), 10.0)
    prices[:, :, :, 1:3] = 2000
    prices[:, :, :, 3:] = 20000
    marks = np.full((len(t), 60, 1, 4), 10.0)
    cfg = np.array([80.0, 2.0, 1.2, 0.25, 0.05, 10.1, 0.06, 0.05, 15, 1, 0.0005, 0.0002, 0.01, 0.0025, 28800])
    return [(t, np.array([[0, len(t)]]), lots, rates, prices, marks)], cfg


def test_no_eligibility_on_horizon_boundary_and_stop_if_overlap():
    start = np.zeros(48, dtype=np.int8)
    start[[3, 8, 23, 24]] = [1, 1, -1, -1]
    hold = np.full(48, 3)
    target, allows = expand_intents(start, hold, np.array([5, 48]), 1)
    np.testing.assert_array_equal(target[3:6, 0], [1, 1, 0])
    assert target[23, 0] == target[24, 0] == -1 and allows.sum() == 4
    start[9] = 1
    with pytest.raises(AssertionError):
        expand_intents(start, hold, np.array([5, 48]), 1)


def test_candidate_exclusion_keeps_carry_and_removes_blank_start():
    cfg = records(1)[1]
    rule = calendar(45, cfg)
    route = Route(np.ones((45 * 24, 2), np.int64), np.ones((45 * 24, 1)), rule, np.ones(45, bool))
    route.orders[10 * 24 : 11 * 24] = 0
    assert 0 in candidate_windows(route, 30) and 10 not in candidate_windows(route, 30)
    route.orders[11 * 24 : 12 * 24] = 0
    assert candidate_windows(route, 30)[0] == 12
    route.orders[11 * 24 : 12 * 24] = 1
    route.calendar[:, 0] = 0
    assert candidate_windows(route, 30)[0] == 11


def test_continuous_ledger_preserves_control_on_paused_dates_and_compares_leverage():
    src, cfg = records(4)
    t = src[0][0]
    entry = np.zeros((len(t), 2), np.int64)
    entry[20:24, 0] = 1
    entry[75:79, 0] = -1
    active = np.array([1, 0, 0, 1], bool)
    permit = np.ones((len(t), 1))
    base = Route(entry, permit, calendar(4, cfg), active)
    src[0][5][21:24, :, :, 1] = 10.5
    src[0][5][21:24, :, :, 3] = 10.4
    src[0][3][21, 0, 2] = 0.01
    quiet = extend_route(base, np.zeros_like(entry), np.zeros_like(permit), 2)
    ref = replay(base, src, cfg, 0, 4, True)
    trial = replay(quiet, src, cfg, 0, 4, True)
    assert ref[0] == trial[0] == 0
    np.testing.assert_array_equal(ref[2], trial[2])
    np.testing.assert_array_equal(ref[4], trial[4])
    assert not trial[2][0, 20] and not trial[2][1, 21]
    settings = cfg.copy()
    settings[1] = 3
    third = replay(quiet, src, settings, 0, 4, True)
    np.testing.assert_array_equal(ref[2][:, 13], third[2][:, 13])
    assert min(ref[2][:, 11]) > min(third[2][:, 11])
    result = summary(*ref[:4], base.calendar, cfg, 10)
    assert result[6] == pytest.approx(result[5] / 96)
    wallet = np.array([80.0, 80.0, 0.0, 80.0, 0.0, 80.0, 80.0, 0.0])
    daily = np.zeros((4, 28))
    daily[:, 11] = np.inf
    run_session(
        *src[0],
        entry,
        permit,
        cfg,
        0,
        len(t),
        wallet,
        int((t[0] + cfg[14]) // 86400),
        daily,
        active,
        base.calendar,
        np.zeros((100, 16)),
        np.zeros((4, 2), int),
    )
    np.testing.assert_array_equal(daily, ref[2])


def test_election_uses_only_prior_matured_days_and_skips_tie():
    orders = np.zeros(72, np.int8)
    orders[[0, 4, 8, 25]] = 1
    y = np.ones((2, 72, 1, 2, 3)) * 6
    flag = np.zeros_like(y, dtype=np.int8)
    flag[1, 25, 0, 1, 0] = 2
    result, trades = daily_proxy(orders, 0, y, flag, 10.0, 4.0)
    assert result[0, 0] == 12 and np.isnan(result[1, 1]) and not trades[1, 1]
    starts, limits = schedule(1, 31, 7, 14, 1, 1)
    score = np.ones((2, 31, 2))
    score[0, 7:] = -100
    score[1, :2] = np.nan
    ix, _best = best_for_group(
        score, np.ones_like(score, dtype=bool), np.ones(31, bool), np.array([0, 1, 2]), limits, 3
    )
    assert ix[1].tolist() == [0, -1] and ix[2].tolist() == [-1, -1]
    intents = np.ones((2, 24 * 31), np.int8)
    intents[1, 24:30] = -1
    choice, _, votes, _ = consensus(
        intents,
        np.array([1, 3]),
        starts,
        np.tile([0, 1], (len(starts), 1)),
        np.tile([1.0, 2.0], (len(starts), 1)),
        7,
        1,
    )
    assert not choice[24:30].any() and choice[30] == 1 and votes[30] == 2 and choice[31:34].sum() == 0
