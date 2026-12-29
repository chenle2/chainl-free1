from __future__ import annotations

import numpy as np
import pytest

from sim.time_coverage import factors
from sim.venue_context import DAY, adjust, available_days, spot_coverage


def test_trading_dates_become_visible_after_close_and_embargo():
    calendar = [n * DAY for n in range(1, 9)]
    times = np.array([DAY, 3 * DAY - 1, 3 * DAY, 6 * DAY])
    np.testing.assert_array_equal(available_days(times, calendar, 3, 1), [0, 0, 1, 3])
    np.testing.assert_array_equal(available_days(times, calendar[:4], 3, 1), [0, 0, 1, 3])
    np.testing.assert_array_equal(available_days(times, [], 3, 1), np.zeros(len(times)))
    with pytest.raises(ValueError, match="日线时间错误"):
        available_days(times, calendar[::-1], 3, 1)


def test_venue_risk_reduces_only_additional_short_notional():
    weights = np.array([[-0.24, -0.23, 0.22], [-0.25, -0.24, 0.25]])
    forecasts = np.array([[-1.0, -1.0, -1.0], [0.1, 0.01, -1.0]])
    days = np.array([[0, 20, 1], [20, 0, 0]])
    traded = np.array([[24, 4, 0], [0, 0, 24]])
    args = weights, forecasts, days, traded, np.array([0, 9 * 3600])
    np.testing.assert_array_equal(adjust(*args, 2, 2, 20, 20), [[0.5, 1, 1], [0, 0, 1]])
    np.testing.assert_array_equal(adjust(*args, 2, 5, 20, 20), [[1, 0.5, 1], [0, 0, 1]])
    np.testing.assert_array_equal(adjust(*args, 2, 8, 20, 20), [[0.5, 1, 1], [1, 0.5, 1]])
    np.testing.assert_array_equal(adjust(*args, 1, 8, 20, 20), np.ones_like(weights))
    np.testing.assert_array_equal(adjust(*args, 2, 10, 20, 20), [[0.5, 0.5, 0.5], [0, 0, 0.5]])


def test_spot_coverage_reset_at_instrument_change():
    flags = np.array([[True], [True], [True], [True], [False], [True], [True]])
    counts = spot_coverage(flags, [(0, 3), (3, 7)], 3)
    assert counts[:, 0].tolist() == [0, 0, 3, 0, 0, 2, 2]


def test_cross_market_intersection_handles_midnight_without_changing_long_targets():
    clock = np.array([22, 23, 24, 30, 31]) * 3600
    signals = np.tile([1.0, -1.0, -1.0, -1.0], (len(clock), 1))
    days = np.tile([0, 0, 20, 0], (len(clock), 1))
    spot = np.tile([0, 0, 0, 24], (len(clock), 1))
    forecast = np.full_like(signals, -0.2)
    forecast[2, 1] = 0.5
    data = signals, forecast, days, spot, clock, 2
    scale = factors(*data, 2, 23, 8, 20, 20)
    assert scale[:, 1].tolist() == [1, 0, 0, 0, 1]
    assert (scale[:, [0, 2, 3]] == 1).all()
    assert factors(*data, 7, 23, 8, 20, 20)[:, 1].tolist() == [1, 0.5, 0, 0.5, 1]
    assert factors(*data, 8, 8, 8, 20, 20)[2, 1] == 1
