from __future__ import annotations

import numpy as np
import pytest

from sim.entry_timing import NAMES, SUMMARY, input_table, summarize


def test_timing_inputs_use_earlier_minutes_and_clear_target_history_on_contract_change():
    clock = np.arange(9) * 3600
    basket = np.array(
        [[-1, 0], [0, -1], [-1, 0], [1, 0], [1, 2], [0, 0], [1, 0], [1, 0], [1, 0]], dtype=np.int8
    )
    records = np.ones((9, 60, 12, 5))
    records[:, :, :, 0] = 100.0
    records[1:, :, 0, 0] = 104.0
    records[0, 12:, 0, 4] = 2
    bars = np.full((9, 60, 12, 4), 100.0)
    positions = np.ones((9, 12, 16))
    ranges = np.array([[0, 7], [7, 9]])
    spec = {"固定": 12, "偏移": 28800, "告警变动": 0.01, "告警成交": 0.05}
    result = input_table(clock, basket, records, bars, positions, ranges, spec)
    assert result[1, NAMES.index("连续时长")] == 2
    assert result[1, NAMES.index("反向增仓")] == 1
    assert result[2, NAMES.index("预警后时长")] == 1
    assert result[3, NAMES.index("连续时长")] == 1
    assert result[4, NAMES.index("当前数量")] == 2
    assert result[7, NAMES.index("连续时长")] == 1
    assert np.isnan(result[7, NAMES.index("前一小时方向变动")])
    assert np.isnan(result[5]).all()
    records[2, 12:] = np.nan
    bars[2, 12:] = np.nan
    positions[3:] = np.nan
    changed = input_table(clock, basket, records, bars, positions, ranges, spec)
    np.testing.assert_array_equal(changed[:3], result[:3])


def test_pair_label_counts_only_first_hour_actual_fills():
    days = np.zeros((2, 28))
    days[:, 0] = days[:, 17] = [80.0, 81.0]
    days[:, 1] = days[:, 18] = [81.0, 83.0]
    days[:, 13] = days[:, 19] = [1.0, 2.0]
    days[:, 2] = [1.1, 2.3]
    days[:, 3] = [0.1, 0.2]
    days[:, 4] = [0, 0.1]
    days[:, 5:7] = 1.0
    fills = np.zeros((4, 16))
    fills[:, 0] = [900, 1200, 86400 + 900, 86400 + 1500]
    fills[:, 2] = [4.0, -4.0, 5.0, -5.0]
    fills[:, 3] = [10.0, 10.275, 8.0, 8.46]
    fills[:, 6] = [0, 1, 0, 2]
    state = np.array([83, 81, 0, 84, 0.12, 83, 81, 4.0])
    amounts = summarize(days, state, fills, 0, 0, -1, 10)
    fields = dict(zip(SUMMARY, amounts, strict=True))
    assert fields["首小时笔数"] == 1 and fields["首小时金额"] == 40 and fields["结算净额"] == 3
    assert np.isnan(summarize(days, state, fills, 0, 3, 102400, 10)[2:]).all()
    days[1, 4] += 0.001
    with pytest.raises(ValueError, match="资金费"):
        summarize(days, state, fills, 0, 0, -1, 10)
