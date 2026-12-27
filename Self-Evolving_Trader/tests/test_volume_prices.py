from zipfile import ZipFile

import numpy as np
import pytest

from microstructure.directional_volume import COLUMNS, check_hours, read_minutes
from sim.execution_prices import Pricing
from sim.scheduled_exit import scheduled_exit
from sim.volume_prices import MinutePrices, execution_window


def store(root, change):
    dest = root / "minutes.zip"
    rows = [",".join(COLUMNS)]
    for i in range(60):
        point = i * 60000
        if i == 33 and change == "gap":
            continue
        line = [
            point,
            100 + i,
            101 + i,
            98 + i,
            100 + i,
            100,
            point + 59999,
            9940 + 100 * i,
            13,
            40,
            4000 + 40 * i,
        ]
        if i == 17 and change == "buy":
            line[9] = 105
        if i == 17 and change == "tick":
            line[6] -= 1
        if i == 17 and change == "value":
            line[10] = 1000
        if i == 17 and change == "repeated":
            line[0] = 16 * 60000
        rows.append(",".join(map(str, line)))
    with ZipFile(dest, "w") as z:
        z.writestr("pair.csv", "\n".join(rows))
    return dest


def test_price_history_matches_minute_direction_capacity_and_time(tmp_path):
    data = read_minutes(store(tmp_path, "intact"), 0, 3600)
    np.testing.assert_array_equal(check_hours(data, [0], [100], [159], [6000], [2400]), np.zeros((1, 4)))
    market = MinutePrices({"X": data}, 0.05, 15, 15)
    assert market.get(0, "X", 2.0, 0) == (100.0, 59, "minute")
    assert market.get(0, "X", 3.0, 60) == (304 / 3, 179, "extended")
    assert market.get(0, "X", -4.0, 0) == (99.25, 119, "extended")
    assert market.get(0, "X", 2.0, 180) == (103.0, 239, "minute")
    assert market.get(0, "X", 30.0, 0)[1] == 899
    assert market.get(0, "X", 30.001, 0) is None
    assert market.get(0, "X", -45.01, 0) is None
    assert market.get(0, "Y", 1.0, 0) is None
    assert market.get(3599, "X", -45.0, 180) == (151.0, 3599, "close")
    assert market.get(3599, "X", 30.0, 0) == (152.0, 3599, "close")
    assert market.get(3599, "X", 30.1, 0) is None
    cases = Pricing(market, dict(slippage=1.0, commission=5.0), 60, 20.0)
    for amount in (2.0, 3.0, 35.0):
        cases(0, "X", amount, 100.0, 1000000.0, 1.0, True)
    assert [r[4] for r in cases.records] == ["minute", "extended", "estimated"]
    assert len(cases.missing) == 1 and cases.missing[0][2] == 35.0


@pytest.mark.parametrize("change", ["gap", "buy", "tick", "value", "repeated"])
def test_minute_input_requires_complete_directional_records(tmp_path, change):
    with pytest.raises(ValueError):
        read_minutes(store(tmp_path, change), 0, 3600)


def test_exit_uses_only_minute_capacity_until_the_position_is_flat(tmp_path):
    data = read_minutes(store(tmp_path, "intact"), 0, 3600)
    sale = scheduled_exit(data, -5.0, 1.0, 3599, 42, 0.05)
    assert (sale.filled, sale.remaining, sale.last_second) == (-5.0, 0, 1199)
    assert sale.notional == 117 * 3 + 118 * 2
    data.quantity[20:, 0] *= 10000
    data.value[20:, 0] *= 10000
    assert scheduled_exit(data, -5.0, 1.0, 3599, 42, 0.05) == sale
    buy = scheduled_exit(data, 3.0, 1.0, 3599, 42, 0.05)
    assert (buy.filled, buy.remaining, buy.last_second) == (3.0, 0, 1199)
    assert buy.notional == 118 * 2 + 119


def test_exit_residual_is_retained_without_a_future_price(tmp_path):
    data = read_minutes(store(tmp_path, "intact"), 0, 3600)
    part = scheduled_exit(data, 7.5, 1.5, 3599, 4, 0.05)
    assert (part.filled, part.remaining, part.last_second) == (6.0, 1.5, 3599)
    none = scheduled_exit(data, -8.0, 4.0, 3599, 4, 0.05)
    assert (none.filled, none.remaining, none.last_second, none.notional) == (0, -8, None, 0)
    with pytest.raises(ValueError, match="重叠"):
        scheduled_exit(data, -1.0, 1.0, 3599, 43, 0.05)
    with pytest.raises(ValueError, match="对齐"):
        scheduled_exit(data, 1.5, 1.0, 3599, 42, 0.05)
    with pytest.raises(ValueError, match="缺少"):
        scheduled_exit(data, 1.0, 1.0, 7199, 42, 0.05)


def test_order_must_not_use_later_bars_or_outlive_its_window(tmp_path):
    sample = read_minutes(store(tmp_path, "intact"), 0, 3600)
    with pytest.raises(ValueError):
        execution_window(sample, 10.0, 20, 0, 0.05, 15, 15)
    with pytest.raises(ValueError):
        execution_window(sample, -4.0, 0, 0, 0.05, 50, 15)
    with pytest.raises(ValueError):
        execution_window(sample, 5.0, 0, 0, 1.1, 15, 15)
    assert execution_window(sample, 10.0, 3600, 0, 0.05, 15, 15) is None
    day = read_minutes(store(tmp_path, "intact"), 0, 600)
    assert execution_window(day, 2.0, 0, 0, 0.05, 15, 15) is None
