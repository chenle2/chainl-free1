from __future__ import annotations

import numpy as np
import pytest

from sim.market_opportunity import (
    directional_inputs,
    execution_target,
    supervised,
    time_cohort,
)
from sim.opportunity_orders import choose_one, preference


def test_trade_input_deadline_precedes_entry_and_price_spike_changes_only_next_hour():
    hours = 72
    clock = np.arange(hours) * 3600
    tape = np.full((hours, 60, 2, 5), 10.0)
    mark = np.full((hours, 60, 2, 4), 10.0)
    market = np.ones((hours, 2, 7))
    market[:, :, 4] = 0.001
    block = np.zeros((hours, 2))
    weights = np.full((hours, 2), 0.25)

    def derive():
        return directional_inputs(clock, tape, mark, market, weights, block, 12, 28800, 0.12)

    prior = derive()
    tape[32, 12:, 0, :] = 45
    mark[32, 12, 0, 1] = 18.0
    block[34, 1] = 1
    x, mask, safe, names, n = derive()
    np.testing.assert_array_equal(prior[0][:33], x[:33])
    np.testing.assert_array_equal(prior[2][:33], safe[:33])
    assert not mask[:25].any() and mask[33, 0].all()
    assert not safe[33, 0, 0] and safe[33, 0, 1] and not mask[34, 1, 0]
    assert len(names) == 27 and n == 5


def test_historical_penalty_keeps_unfilled_zero_and_purges_immature_outcomes():
    raw = np.array([[2.0, 3.0, 0.01, 7.0, 1.0], [4.0, 4.0, 7.0, 6.0, 1.0]])
    flags = np.array([[0, 0, -1, 1, -2], [0, -1, -1, 0, -2]])
    result = execution_target(raw, flags, 48.0)
    np.testing.assert_allclose(result, [3, 1.5, 0, -21, np.nan], equal_nan=True)
    clock = np.arange(240) * 3600
    first = clock[216]
    ids = time_cohort(clock, first, 4, 1, 4, 0, 0)
    assert len(ids) == 24 and clock[ids[-1]] + 4 * 3600 <= first - 86400
    clean = np.zeros((240, 2, 2, 5))
    valid = np.ones((240, 2, 2), dtype=bool)
    valid[ids[0], 1, :] = False
    _, _, w = supervised(clean, clean[:, :, :, 0], valid, ids, 5)
    assert w[:2].sum() == pytest.approx(w[2:6].sum())
    with pytest.raises(ValueError):
        time_cohort(clock, first, 4, 0, 4, 0, 0)


def test_rolling_order_never_reopens_between_candidates_or_across_midnight():
    n = 48
    clock = np.arange(n) * 3600
    signals = np.ones((n, 2))
    choices = np.tile([1, -2], (n, 1))
    legal = np.ones((n, 2, 2), dtype=bool)
    scores = np.zeros((2, n, 2, 2))
    scores[1, :, 0, 1] = 0.3
    scores[1, :, 1, 0] = 0.7
    safe = legal.copy()
    safe[2, 1, 0] = False
    score = preference(4, choices, signals, legal, safe, scores)
    targets, enabled = choose_one(clock, score, legal, 4, 2, 4, 3, 0)
    assert targets[2:6, 0].tolist() == [1, 1, 1, 0] and enabled[2:6].sum() == 1
    assert targets[22:26, 0].tolist() == [-2, -2, 0, 0]
    legal[2, 0, 0] = False
    flipped, permitted = choose_one(clock, score, legal, 6, 2, 4, 3, 0)
    assert not permitted[2].any() and not flipped[2].any() and flipped[6, 0] == 2
