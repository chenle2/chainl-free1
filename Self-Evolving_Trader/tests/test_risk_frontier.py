from __future__ import annotations

import numpy as np
import pytest

from sim.bounded_exits import compare, configure, nomination
from sim.risk_frontier import difference, scaled, select
from sim.risk_paths import Route, calendar, replay, summary
from sim.signal_refresh import change_at, guard, movement


def feed(sign):
    t = np.arange(48) * 3600 + 1672588800
    lot = np.array([[[1.0, 1.0], [1.0, 1.0], [5.0, 5.0]]])
    market = np.zeros((48, 2, 7))
    market[:, :, 4] = 0.001
    x = np.full((48, 60, 2, 5), 10.0)
    x[:, :, :, 1:3] = 2000
    x[:, :, :, 3:] = 20000
    prices = np.full((48, 60, 2, 4), 10.0)
    policy = np.zeros((48, 2), int)
    policy[2] = [sign, 2 * sign]
    cfg = np.array([80.0, 2, 1.2, 0.25, 0.05, 10.1, 0.06, 0.05, 15, 1, 0.0005, 0.0002, 0.01, 0.0025, 28800])
    route = Route(policy, np.ones((48, 2)), calendar(2, cfg), np.ones(2, bool))
    return [(t, np.array([[0, 48]]), lot, market, x, prices)], route, cfg


@pytest.mark.parametrize("side", [-1, 1])
def test_fresh_check_drops_stale_entry_not_existing_orders(side):
    market, raw, cfg = feed(side)
    marks = market[0][5]
    marks[2, 14, 0, :] = 10 - side
    movement_at_entry = change_at(marks, 12, 15, 0)
    rule = (0.03, 0.015, 0.6, 0, 0)
    fixed, events, trigger = guard(raw, movement_at_entry, movement(movement_at_entry, 2), rule, 2)
    assert events.sum() == 1 and events[2] and trigger[0, 7]
    assert fixed.permitted[2].sum() == 0 and raw.permitted[2].sum() == 2
    assert np.array_equal(raw.orders, fixed.orders)
    _, _, days, _, orders = replay(fixed, market, cfg, 0, 2, True)
    assert not len(orders) and not days[:, 5].any()
    earlier = change_at(marks, 12, 15, 1)
    assert not guard(raw, earlier, movement(earlier, 2), rule, 2)[1].any()
    marks[2, 15:] = 10000
    np.testing.assert_array_equal(movement_at_entry, change_at(marks, 12, 15, 0))
    with pytest.raises(ValueError):
        change_at(marks, 12, 15, 3)


def test_profit_target_cannot_expand_collateral_or_remove_early_exit_budget():
    market, raw, cfg = feed(1)
    normal = np.array([False, True])
    spec = {"目标": 10, "名义": 1.2, "杠杆": 2, "日损": 0.05}
    test, params = configure(raw, normal, (10, 1, 0.1, 0.5, 15.0, 0.06, 0.04), cfg, spec)
    np.testing.assert_allclose(test.calendar[:, 4], [0.6, 1.2])
    np.testing.assert_allclose(test.calendar[:, 7], [0.02, 0.04])
    assert (test.calendar[:, 6] == 15).all()
    assert params[1] == 2 and params[2] == 1.2 and params[7] == 0.04
    assert cfg[7] == 0.05
    with pytest.raises(ValueError):
        configure(raw, normal, (10, 1, 0.25, 0.5, 15.0, 0.07, 0.04), cfg, spec)
    with pytest.raises(ValueError):
        scaled(raw, normal, 0.3, 0.5, spec)
    case = replay(test, market, params, 0, 2, True)
    assert case[0] == 0
    report = summary(*case[:4], test.calendar, params, 10)
    assert report[2] == 2 and report[5] < 0
    assert report[14] == 2 and case[2][0, 7] <= 48.0


def test_different_profit_screen_and_risk_assessments():
    before = [0, -1, 365, 365, 90.0, 10.0, 0.001, 12.0, -5.0, -3.0, 6.0, 2.0, 0.4, 47.0]
    better = before.copy()
    better[5] += 12
    worse_tail = better.copy()
    worse_tail[9] -= 0.01
    lower_buffer = better.copy()
    lower_buffer[12] -= 0.01
    invalid = better.copy()
    invalid[0] = 1
    assert difference(before, better)[-1] == 1 and compare(before, better)[-1] == 1
    assert difference(before, worse_tail)[-1] == 0
    assert compare(before, lower_buffer)[-1] == 0 and difference(before, lower_buffer)[-1] == 1
    assert compare(before, invalid)[0] is None
    grid = np.array([[difference(before, v)] * 2 for v in (better, worse_tail, invalid)], float)
    selected, accepted = select(grid, [(1,), (1,), (1,)])
    assert accepted.tolist() == [True, False, False] and selected == [0]
    result, rows = nomination(
        {0: [before] * 4, 1: [worse_tail] * 4, 2: [better] * 4, 3: [invalid] * 4}, [(2,)] * 4
    )
    assert result == [2] and len(rows) == 2
