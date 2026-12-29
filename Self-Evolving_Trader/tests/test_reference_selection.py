from __future__ import annotations

import numpy as np

from sim.individual_routing import fixed_actions, flags, individual_routing, variants
from sim.reference_selection import fixed_contribution, routed_signals, selection_matrix


def test_daily_router_rejects_unsettled_equal_or_unknown_advice():
    dates = 1672588800 + np.arange(-120, 60) * 86400
    spec = {
        "先前记录": 120,
        "隔离": 1,
        "窗口": [30, 90],
        "最低活跃天": 12,
        "时间偏移": 28800,
        "规则": list(range(8)),
    }
    net = np.ones((4, 2, len(dates)))
    net[0] = -1.0
    net[3] = 1000.0
    valid = np.ones(net.shape, dtype=bool)
    traded = np.ones_like(valid)
    valid[3, 0, 118] = False
    mask, pause, *_ = selection_matrix(dates, net, valid, traded, 0, spec)
    assert pause.all() and not mask[0].any() and (mask[1] == -1).all()
    assert (mask[2] == 1).all()
    net[2, :, 119] = 1000.0
    newer = selection_matrix(dates, net, valid, traded, 0, spec)[0]
    assert np.array_equal(newer[:, 0], mask[:, 0]) and newer[2, 1] == 2
    assert newer[5, 1] == 1 and newer[5, 7] == 2
    traded[1:, :, 0:120] = False
    limited = selection_matrix(dates, net, valid, traded, 0, spec)[0]
    assert limited[2, 0] == -1 and limited[2, 1] == -1


def test_switch_applies_only_to_future_hours_and_credits_no_duplicate_cash():
    start = 1672588800
    calendar = start + np.arange(3) * 86400
    clock = start + np.arange(-4, 75) * 3600
    actions = np.zeros((2, 3, 24, 2), dtype=np.int8)
    actions[0, :, :, 0] = 2
    actions[1, :, :, 0] = -3
    chosen = np.array([0, -1, 1])
    result = routed_signals(clock, calendar, chosen, actions, 28800)
    assert not result[:4].any() and (result[4:28, 0] == 2).all()
    assert not result[28:52].any() and (result[52:76, 0] == -3).all() and not result[76:].any()
    assert not result.flags.writeable
    pnl = np.array([[2, 4, -3], [-2, 3, 5]], dtype=float)
    states = np.zeros_like(pnl)
    changes = fixed_contribution(pnl, states, chosen, np.zeros(3, dtype=int))
    np.testing.assert_array_equal(changes, [0, -4, 8])
    states[1, 2] = 2
    assert np.isnan(fixed_contribution(pnl, states, chosen, np.zeros(3, dtype=int))[-1])


def test_each_strategy_controls_its_own_history_and_trades_at_most_once_per_opportunity():
    versions = [(36, 45), (56, 52), (36, 52)]
    options = variants(versions, [56, 52])
    assert len(set(options)) == 9 and options[:2] == [(1, 0), (1, 2)]
    cash = np.ones((3, 130))
    cash[0] *= -1
    cash[2] *= -2
    valid = np.ones_like(cash, dtype=bool)
    valid[2, 110] = False
    params = {"准备天数": 120, "隔离": 1, "回看": [30, 90]}
    guard = flags(cash, valid, params)
    assert guard[0].all() and not guard[1:].any()
    policy = individual_routing(guard, 1, options)
    values = fixed_actions(cash[:, 120:], policy)
    assert (values[:, 0] == 1).all() and (values[:, 1] == 1).all()
    assert (values[:, options.index((0, 2))] == 0).all() and (values[:, options.index((0, 1))] == -1).all()
    cash[0, 119] = 500
    changed = flags(cash, valid, params)
    assert changed[0, 0] and not changed[0, 1]
