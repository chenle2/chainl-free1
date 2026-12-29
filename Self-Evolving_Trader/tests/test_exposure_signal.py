from __future__ import annotations

import numpy as np
import pytest

from sim.exposure_signal import measurements, percentiles, schedules
from sim.minute_archive import load_arrays, save_array, season


def test_daily_history_begins_after_embargo_and_never_joins_unrelated_symbols(tmp_path):
    t = np.arange(24 * 80)
    close = np.exp(np.sin(t[:, None] / 12) * np.array([0.03, 0.04, 0.02, 0.05]))
    symbols = np.tile(["A", "B", "C", "D"], (len(t), 1))
    folder = tmp_path / "inputs"
    meta = {
        "2024-0-quotes": save_array(folder, "2024-0-quotes", close),
        "2024-0-names": save_array(folder, "2024-0-names", symbols),
    }
    check = season(load_arrays(folder, meta, 2), (2024, 0))
    assert not check["quotes"].flags.writeable
    anchors = np.arange(0, len(t), 24)
    a = measurements(check["quotes"], check["names"], anchors, 3)
    assert np.isnan(a[1]).all() and np.isfinite(a[2]).all()
    close[anchors[65] - 1 :] *= 25
    np.testing.assert_array_equal(a[:66], measurements(close, symbols, anchors, 3)[:66])
    symbols[anchors[20] - 8 :, :2] = ["B", "A"]
    assert np.isnan(measurements(close, symbols, anchors, 3)[20]).all()
    ranks = percentiles(a, 70, 60)
    assert np.isnan(ranks[61]).all() and np.isfinite(ranks[62]).all()
    path = folder / "2024-0-quotes.npy"
    with path.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError):
        load_arrays(folder, meta, 2)


def test_collateral_and_exposure_have_distinct_controls():
    ranks = np.array([[0.2, 0.91, 0.6], [0.9, 0.8, 0.7], [np.nan, np.nan, np.nan]])
    plans = schedules(ranks, [1, 2, 3, 5])
    np.testing.assert_array_equal(plans[4], [[3, 3], [1, 1], [2, 2]])
    np.testing.assert_array_equal(plans[9, :, 1], plans[4, :, 1])
    np.testing.assert_array_equal(plans[10, :, 1], plans[1, :, 1])
    assert np.all(plans[:, :, 0] >= plans[:, :, 1])
