import numpy as np
import pytest

from sim.volume_allocation import match_volume


def trade(initial, goals, capacity, prices, budget, fraction, limit, step):
    n = len(initial)
    return match_volume(
        np.asarray(initial, float),
        np.asarray(goals, float),
        np.full(n, step),
        np.full(n, step),
        np.full(n, 1.0),
        budget,
        limit,
        fraction,
        prices,
        capacity,
        prices[:, :, None] * capacity,
    )


def test_earlier_sales_release_budget_only_for_the_next_minute():
    prices = np.full((2, 3), 10.0)
    flows = np.zeros((2, 3, 2))
    flows[0, :, 0] = [1200.0, 800.0, 0]
    flows[1, :, 1] = [2000.0, 600.0, 2000.0]
    final, average, last, fills, bound = trade([100, 0], [0, 100], flows, prices, 1000.0, 0.05, 1.0, 1.0)
    np.testing.assert_array_equal(fills, [[-60, -40, 0], [0, 30, 70]])
    np.testing.assert_allclose(final, [0.0, 100.0])
    np.testing.assert_allclose(average, [10.0, 10.0])
    np.testing.assert_array_equal(last, [1, 2])
    assert bound[1] and not bound[0]
    inventory = np.asarray([100, 0])[:, None] + fills.cumsum(1)
    assert (np.abs(inventory) * prices).sum(0).max() <= 1000.0


def test_unavailable_capacity_keeps_prior_holdings_and_limits_partial_execution():
    prices = np.array([[10.0, 11.0, 12.0], [3.0, 4.0, 5.0]])
    alternatives = np.zeros((2, 3, 2))
    alternatives[0, :, 0] = [23.0, 13.0, 27.0]
    alternatives[1, :, 1] = 900.0
    final, price, last, lots, constrained = trade(
        [20.0, -20.0], [0.0, -40.0], alternatives, prices, 1000.0, 0.05, 0.5, 0.5
    )
    np.testing.assert_allclose(final, [17.5, -20.0])
    np.testing.assert_array_equal(last, [2, -1])
    np.testing.assert_array_equal(lots[0], [-2, -1, -2])
    assert price[0] == pytest.approx(11.0)
    assert not constrained.any()


def test_reverse_position_closes_first_and_preserves_per_asset_cap():
    prices = np.full((1, 3), 10.0)
    cap = np.full((1, 3, 2), 2000.0)
    final, avg, last, fills, bound = trade([20], [-50], cap, prices, 1000.0, 0.05, 0.25, 0.1)
    np.testing.assert_allclose(final, [-25.0])
    np.testing.assert_array_equal(fills, [[-200, -250, 0]])
    assert last[0] == 1 and bound[0] and avg[0] == 10.0


def test_long_and_short_budget_is_shared_before_observing_this_minute():
    prices = np.full((2, 1), 5.0)
    cap = np.zeros((2, 1, 2))
    cap[1, 0, 0] = 10000.0
    final, _, _, _, bound = trade([0, 0], [200, -200], cap, prices, 1000.0, 0.05, 1.0, 1.0)
    np.testing.assert_allclose(final, [0.0, -100.0])
    assert bound.all()


def test_fraction_and_quantity_validation():
    prices = np.full((1, 2), 10.0)
    cap = np.full((1, 2, 2), 100.0)
    with pytest.raises(ValueError, match="参与率"):
        trade([0], [1], cap, prices, 1000.0, -1.0, 1.0, 0.1)
    with pytest.raises(ValueError, match="精度"):
        trade([0.11], [1.0], cap, prices, 1000.0, 0.05, 1.0, 0.1)
