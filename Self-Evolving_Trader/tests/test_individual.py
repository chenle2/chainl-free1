from zipfile import ZipFile
import numpy as np
import pytest
from microstructure.individual import inspect_day, trade_day
from microstructure.directional_volume import check_hours

DAY = 1730073600


def prices(tmp_path, rows):
    path = tmp_path / "day.zip"
    with ZipFile(path, "w") as z:
        z.writestr(
            "day.csv",
            "id,price,qty,quote_qty,time,is_buyer_maker\n"
            + "".join(
                f"{seq},{price},{qty},{amount},{DAY * 1000 + ms},{maker}\n"
                for seq, price, qty, amount, ms, maker in rows
            ),
        )
    return path


def test_raw_tape_and_directional_aggregation_across_blocks(tmp_path):
    sequence = [
        (31, 5, 2, 10, 60000, True),
        (32, 4, 3, 12, 60000, False),
        (33, 7, 5, 35, 119999, True),
        (34, 6, 1, 6, 120000, False),
        (35, 7, 2, 14, 86399999, False),
    ]
    day = trade_day(prices(tmp_path, sequence), DAY, 8, 2)
    assert (day.first_id, day.last_id, day.missing) == (31, 35, ())
    assert day.counts.sum() == 5 and day.counts[1] == 3
    np.testing.assert_array_equal(
        day.minutes.bars[:4], [[8, 8, 8, 8], [5, 7, 4, 7], [6, 6, 6, 6], [6, 6, 6, 6]]
    )
    np.testing.assert_array_equal(day.minutes.quantity[1:3], [[7, 3], [0, 1]])
    np.testing.assert_array_equal(day.minutes.value[1:3], [[45, 12], [0, 6]])
    diff = check_hours(
        day.minutes,
        np.arange(DAY, DAY + 86400, 3600),
        np.r_[8, np.full(23, 6)],
        np.r_[np.full(23, 6), 7],
        np.r_[11, np.zeros(22), 2],
        np.r_[4, np.zeros(22), 2],
    )
    assert not diff.any()
    for length in [1, 3, 10]:
        copy = trade_day(prices(tmp_path, sequence), DAY, 8, length)
        np.testing.assert_array_equal(copy.minutes.bars, day.minutes.bars)
        np.testing.assert_array_equal(copy.counts, day.counts)


def test_raw_gaps_include_both_timestamps_and_prior_ids(tmp_path):
    rows = [(7, 4, 1, 4, 2, False), (9, 4, 2, 8, 4, True), (14, 4, 3, 12, 5, False)]
    day = inspect_day(prices(tmp_path, rows), DAY, 4, 2)
    with pytest.raises(ValueError, match="编号不连续"):
        trade_day(prices(tmp_path, rows), DAY, 4, 2)
    assert day.missing == ((7, 9, DAY * 1000 + 2, DAY * 1000 + 4), (9, 14, DAY * 1000 + 4, DAY * 1000 + 5))


def test_inconsistent_amount_retains_original_record_for_independent_review(tmp_path):
    path = prices(tmp_path, [(17, 69100, 479.97, 3.3165927, 1000, False)])
    observed = inspect_day(path, DAY, 69000, 1)
    assert observed.inconsistent == ((17, DAY * 1000 + 1000, 69100.0, 479.97, 3.3165927, False),)
    assert observed.minutes.value[0, 1] == pytest.approx(33165927.0)
    with pytest.raises(ValueError, match="成交额"):
        trade_day(path, DAY, 69000, 1)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ((7, 3, 1, 3, 11, False), "编号"),
        ((8, 4, 1, 4, 5, True), "时间"),
        ((8, 3, 1, 3, 86400000, True), "时间"),
        ((8, 3, 1, 4, 11, True), "成交额"),
        ((8, 3, 1, 3, 11, "invalid"), "主动方向"),
        ((8, 3, -1, -3, 11, False), "成交额"),
    ],
)
def test_corrupt_trades_are_rejected_across_chunks(tmp_path, row, message):
    with pytest.raises(ValueError, match=message):
        trade_day(prices(tmp_path, [(7, 3, 1, 3, 10, False), row]), DAY, 3, 1)
