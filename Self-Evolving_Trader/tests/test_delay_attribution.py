from __future__ import annotations

import numpy as np
import pytest

from sim.delayed_entry import (
    age_of_target,
    breaches,
    decompose,
    mark_cost,
    pause_rate,
    suppress,
)


def test_waiting_period_is_causal_and_resets_on_direction_and_month():
    target = np.array([1, 2, 3, -1, -1, -1, -1, 0, 1], dtype=float)[:, None]
    spans = [(0, 5), (5, 9)]
    age = age_of_target(target, spans)
    assert age[:, 0].tolist() == [0, 1, 2, 0, 1, 0, 1, 0, 0]
    score = np.array([0, 1, 0, 0, 1, -1, 1, 0, 1])[:, None]
    rates, last = pause_rate(target, score, spans, 0.0)
    assert list(rates[:5]) == [0] * 5 and list(rates[5:]) == [0.4] * 4
    assert last == pytest.approx(2 / 3)
    clock = 3600 * np.arange(len(score))
    delayed = suppress(age, score, rates, clock, 2, 1, [8])
    assert not delayed[1] and delayed[3] and delayed[5]
    chosen = suppress(age, score, rates, clock, 7, 0, [8])
    shorter = suppress(age[:7], score[:7], rates[:7], clock[:7], 7, 0, [8])
    np.testing.assert_array_equal(chosen[:7], shorter)


def test_day_boundary_and_price_gaps():
    prices = np.array([80.2, 80.1, 79.6, 79.1, 78.5, np.nan, 79.6])
    days, worst = breaches(prices, 16 * 3600 - 120, 80.0, 0.8)
    assert len(days) == 1 and days[0][:3] == (2, 3, 4)
    assert days[0][3:] == pytest.approx((80.1, 0.5, 1.0, 1.6))
    assert worst == pytest.approx(1.6)
    prices[1] = np.nan
    with pytest.raises(ValueError, match="日初缺价"):
        breaches(prices, 16 * 3600 - 120, 80, 0.8)


def test_decompose_short_at_funding_boundary_and_exit():
    mark = np.full((2, 60, 1, 4), 10.0)
    mark[1, :, 0, 3] = 10.4
    hour = np.zeros((2, 1, 7))
    hour[:, :, 4] = 0.01
    hour[1, 0, 2] = 0.002
    prices = [np.array([0, 3600]), None, None, hour, None, mark]
    cfg = [0, 0, 0, 5.0, 1.0]
    exits = np.array([[3660, 0, 4, 2, 10.5, 0.0105, 10, 0, 0, 300, 3660]])
    funding = decompose(60, prices, exits, cfg)[0]
    closing = decompose(61, prices, exits, cfg)[0]
    first = mark_cost(10.0, -2, 0.01, 0.0006)
    last = mark_cost(10.4, -2, 0.01, 0.0006)
    assert funding[-2] == pytest.approx(-0.8 + first - last + 0.004)
    assert closing[-2] == pytest.approx(-0.2 + last - 0.0105)
    assert decompose(62, prices, exits, cfg) == []
