from __future__ import annotations

import numpy as np
import pytest

from sim.entry_policy import (
    DAY,
    HOUR,
    decisions,
    pause_periods,
    timing_events,
    train_fold,
)
from sim.entry_timing import NAMES, SUMMARY

SPEC = {
    "偏移": 28800,
    "校准天数": 28,
    "训练上限": 720,
    "预热天数": 21,
    "样本数": 64,
    "活跃天数": 21,
    "叶子下限": 5,
    "叶子数": 5,
    "步数": 12,
    "学习率": 0.1,
    "正则化": 1,
    "种子": 225,
    "截断": 4,
    "改进门槛": 0.15,
    "加严门槛": 0.35,
    "滞后": 168,
    "模型": list(range(5)),
    "信号": list(range(12)),
}


def intervals():
    n = DAY * 45 // (6 * HOUR)
    tick = -28800 + np.arange(n) * (6 * HOUR)
    midnight = (tick + 28800) // DAY * DAY - 28800
    features = np.zeros((n, len(NAMES)), float)
    features[:, 1] = 1
    features[:, 2] = np.arange(n) % 11
    features[:, 5] = -1
    features[::3, 14] = np.nan
    y = np.zeros((n, 3, len(SUMMARY)), float)
    y[:, 1, 9] = np.where(features[:, 2] >= 6, 2, -3)
    y[:, 2, 9] = -y[:, 1, 9]
    return {
        "stamp": tick,
        "x": features,
        "y": y,
        "active": np.arange(n) % 5 != 0,
        "finish": midnight + 2 * DAY,
        "maturity": midnight + 3 * DAY,
    }


def test_forecasts_ignore_unavailable_cash_and_duplicate_intervals():
    data = intervals()
    begin = 32 * DAY - 28800
    end = begin + 10 * DAY
    events = timing_events(data, SPEC)
    ix, pred, rows = train_fold(events, begin, end, SPEC)
    assert (pred[:, 0] > 0.15).any() and (pred[:, 0] < -0.15).any()
    assert all(r[5] <= begin for r in rows)
    changed = intervals()
    changed["y"][events.maturity > begin, :, 9] = 1e4
    changed["x"][events.clock >= end] = np.nan
    altered = timing_events(changed, SPEC)
    _, after, _ = train_fold(altered.prefix(int(ix[len(ix) // 2])), begin, end, SPEC)
    np.testing.assert_array_equal(after, pred[: len(after)])
    altered_data = intervals()
    altered_data["maturity"][0] -= 1
    with pytest.raises(ValueError, match="隔离"):
        timing_events(altered_data, SPEC)
    data["stamp"][0] = data["stamp"][1]
    with pytest.raises(ValueError, match="时点"):
        timing_events(data, SPEC)


def test_waiting_blocks_only_eligible_hours_and_enforces_recovery():
    clocks = HOUR * np.array([1, 2, 3, 4, 5, 8, 9, 10])
    allowed = np.array([True, True, True, True, False, True, True, True])
    signal = np.ones(len(clocks), dtype=bool)
    np.testing.assert_array_equal(pause_periods(clocks, signal, allowed, 1), [1, 0, 1, 0, 0, 1, 0, 1])
    np.testing.assert_array_equal(pause_periods(clocks, signal, allowed, 3), [1, 1, 1, 0, 0, 1, 1, 1])
    events = timing_events(intervals(), SPEC)
    scores = np.full((len(events.clock), 5), 0.2)
    scores[:80, :] = np.nan
    masks = decisions(events, scores, SPEC)
    assert masks[1].any() and not masks[:, ~events.active].any()
    assert not masks[0].any() and not masks[2].any() and not masks[8].any()
    assert not masks[:, :80].any() and not masks[9, :108].any()
    earlier = decisions(events.prefix(129), scores[:129], SPEC)
    np.testing.assert_array_equal(earlier, masks[:, :129])
