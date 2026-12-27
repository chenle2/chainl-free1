import time

import pytest

from microstructure.watch import atomic_json, capture_depth, depth_symbols, valid_depth


def sample(stamp):
    return dict(E=stamp - 25, received=stamp, bids=[["12.34", "200"]], asks=[["12.35", "50"]])


def test_usable_depth_can_be_reopened_and_gaps_remain_visible(tmp_path):
    at = (int(time.time()) // 3600 - 1) * 3600
    atomic_json(
        tmp_path / "quotes.json",
        dict(market="perp", fixed=dict(perp=["BTCUSDT", "ETHUSDT"]), additional=["ETHUSDT", "ABCUSDT"]),
    )
    names = depth_symbols(tmp_path)
    assert names == ["ABCUSDT", "BTCUSDT", "ETHUSDT"]
    (tmp_path / "depth").mkdir()
    full = tmp_path / "depth" / f"{at}.json"
    atomic_json(full, {"BTCUSDT": sample(at * 1000 - 14567), "ETHUSDT": sample(at * 1000 - 20000)})
    content = full.read_bytes()
    assert capture_depth(tmp_path, names, at) == ["ABCUSDT"]
    assert full.read_bytes() == content


@pytest.mark.parametrize("milliseconds", [1, 7000, 11000, 25000, 27578, 30000])
def test_depth_is_checked_against_settlement_window(milliseconds):
    valid_depth("BTCUSDT", sample(18000000 - milliseconds), 18000)


@pytest.mark.parametrize("milliseconds", [0, -1, 30001])
def test_price_after_boundary_or_before_window_rejected(milliseconds):
    with pytest.raises(ValueError):
        valid_depth("BTCUSDT", sample(18000000 - milliseconds), 18000)


def test_exchange_time_and_duplicate_price_levels_are_checked():
    item = sample(17999500)
    item["E"] = 18000000
    with pytest.raises(ValueError):
        valid_depth("BTCUSDT", item, 18000)
    supplied = sample(17994000)
    supplied["asks"] *= 2
    with pytest.raises(ValueError):
        valid_depth("BTCUSDT", supplied, 18000)
