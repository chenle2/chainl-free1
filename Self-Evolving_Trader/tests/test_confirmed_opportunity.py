from __future__ import annotations

import numpy as np
import pytest

from sim.conditional_opportunity import blocks, fit, outcomes, predict, strongest
from sim.confirmed_opportunity_filters import confirmation, matched_indices
from sim.matched_filter import affected, filtered, pauses
from sim.risk_paths import Route, calendar, expand_intents
from sim.sparse_overlay import supplemental, timeline_blocked


def route():
    cfg = np.array([80.0, 2.0, 1.2, 0.25, 0.05, 10.1, 0.06, 0.05, 15, 1, 0.0005, 0.0002, 0.01, 0.0025, 28800])
    trades = np.zeros((48, 2), np.int64)
    trades[2:5, 0] = 1
    trades[3, 1] = -2
    return Route(trades, np.ones((48, 20)), calendar(2, cfg), np.array([True, False]))


def test_prediction_pairs_use_only_earlier_labels():
    clock = 1672588800 + np.arange(24 * 445) * 3600
    params = {
        "偏移": 28800,
        "隔离": 1,
        "间隔": 2,
        "起点": 1704038400,
        "训练天": 24,
        "截断": [-8, 15],
        "目标": 10.0,
        "日损": 4.0,
        "惩罚": 48,
    }
    first = blocks(clock, params)[0]
    a, b, i, j = first
    assert b + 24 == i and i > b > a >= 0
    x = np.random.default_rng(9).normal(size=(j, 3, 70)).astype(np.float32)
    valid = np.ones(x.shape[:2], bool)
    net = np.stack([x[:, :, :3] * 4] * 2)
    status = np.zeros_like(net, dtype=np.int8)
    status[0, b - 1, 1, 1] = 1
    original = outcomes(net, status, valid, params)
    np.testing.assert_allclose(original[:, :, :, 1].sum(1), 0, atol=3e-6)
    config = {
        "max_iter": 8,
        "max_leaf_nodes": 4,
        "min_samples_leaf": 20,
        "random_state": 17,
        "early_stopping": False,
    }
    model, d, records = fit(x, original, valid, first, config, 3, 0)
    before = predict(model, d, x[i:j], valid[i:j])
    assert records == 24 * 24 * 3 and d == 70
    net[:, b:] *= -1
    changed = outcomes(net, status, valid, params)
    revised, dim, _ = fit(x, changed, valid, first, config, 3, 0)
    after = predict(revised, dim, x[i : i + 10], valid[i : i + 10])
    np.testing.assert_array_equal(before[:10], after)
    valid[i] = False
    assert strongest(before, valid[i:j])[0] == -1


def test_missing_predicate_skips_current_candidate_only():
    predictions = np.ones((48, 40, 8, 3), np.float32)
    predictions[2:5, 1, 3, 1] = -0.2
    predictions[4, 1] = np.nan
    src = route()
    masks = pauses(src, predictions, {"条件": list(range(16)), "盈利率": 0.4, "阈值": 0.25})
    assert np.flatnonzero(masks[1]).tolist() == [2, 3]
    assert np.flatnonzero(masks[10]).tolist() == [2]
    assert np.flatnonzero(masks[11]).tolist() == [3]
    edited = filtered(src, masks[1])
    assert edited.permitted[3].sum() == 0 and edited.orders[3].tolist() == [1, -2]
    assert src.permitted[3].sum() == 20
    terms = confirmation(predictions[:, :, :, 1], np.zeros((48, 40, 70)), 10000)
    assert not terms[:, 4, 1].any()
    policies = np.array([[0.0, 1.0, 2.0], [1.0, 1.0, 2.0]])
    assert matched_indices(policies, [0]) == [0, 1]
    with pytest.raises(ValueError):
        matched_indices(policies[:1], [0])


def test_new_signal_cannot_displace_primary_target_or_anticipate_it():
    src = route()
    orders = np.zeros(48, np.int8)
    orders[1] = 3
    orders[8] = 4
    orders[24] = -7
    held, allowed = expand_intents(orders, np.full(48, 6), np.array([48]), 20)
    combined = supplemental(src, held, allowed, 4)
    assert combined.orders[:8, 0].tolist() == [0, 3, 1, 1, 1, 0, 0, 0]
    assert combined.orders[8, 0] == 4 and combined.orders[24, 0] == -7
    assert combined.permitted[1, 2] == 1 and not combined.permitted[9].any()
    before = combined.orders[:2].copy()
    src.orders[2:5] = 0
    new = supplemental(src, held, allowed, 4)
    np.testing.assert_array_equal(new.orders[:2], before)
    assert new.orders[2, 0] == 3
    reserve = supplemental(src, held, allowed, 3)
    assert reserve.calendar[1, 4] == 0.6 and reserve.calendar[0, 4] == 1.2
    assert reserve.calendar[1, 7] == 0.025
    assert reserve.orders[1, 0] == 0 and reserve.orders[24, 0] == -7


def test_execution_counts_use_distinct_hours_and_contracts():
    a = np.zeros((3, 7))
    a[:, 0] = [900, 900, 4500]
    a[:, 1] = [1, 2, 1]
    a[:, 2] = [10, 20, 10]
    b = a[:2].copy()
    b[0, 2] = 8
    assert affected(a, b, np.array([False, True]), 0) == [1, 3, 2, 1, 1, 0]
    assert timeline_blocked(a, b) == [3, 2, 2, 1, 0, 1]
    with pytest.raises(ValueError):
        affected(a, b, np.array([True, True]), 0)
