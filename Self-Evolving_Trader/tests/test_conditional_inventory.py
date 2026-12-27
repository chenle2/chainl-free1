import numpy as np

from sim.legacy_replay import trade_path
from sim.paper import apply_fill


def test_same_direction_during_a_conditional_trade_matches_live_paper_units():
    stamps = np.arange(24, 27, dtype=np.int64) * 3600
    prices = np.full((3, 4), 100.0)
    regular = np.full_like(prices, 0.10)
    alternate = np.full_like(prices, 0.25)
    alternate[1, 1] = -0.25
    result, fees, funding, count, gross, holdings = trade_path(
        stamps,
        prices,
        prices,
        np.zeros_like(prices),
        np.full_like(prices, 0.1),
        np.full(4, 0.1),
        np.full(4, 0.1),
        np.full(4, 5.0),
        prices,
        prices,
        regular,
        alternate,
        np.zeros(3, dtype=bool),
        np.array([False, True, False]),
        (1, 5.0, 2.0, True, 24, 0.1),
        4.0,
        1.0,
        5.0,
        10000.0,
    )
    depth = dict(bids=[[99.9, 1000.0]], asks=[[100.1, 1000.0]])
    rules = dict(step=0.1, minimum=0.1, notional=5.0)
    pricespec = dict(spread=4.0, slippage=1.0, commission=5.0)
    for i in range(4):
        position = dict(qty=holdings[0, i], entry=100.0, cash=0.0, realized=0.0, fees=0.0, fills=0)
        fill = apply_fill(
            position, "PAIR", np.sign(alternate[1, i]), depth, rules, 2500.0, pricespec, int(stamps[1]) * 1000
        )
        assert bool(fill) == (i == 1)
        assert holdings[1, i] == position["qty"]
    np.testing.assert_array_equal(holdings[2], holdings[0])
    np.testing.assert_array_equal(count, np.array([4.0, 1.0, 1.0]))
    np.testing.assert_allclose(result.sum(), -fees.sum(), atol=1.0e-8)
    assert np.all(funding == 0.0) and gross.max() <= 10000.0
