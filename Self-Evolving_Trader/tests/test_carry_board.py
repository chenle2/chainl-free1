from __future__ import annotations

import numpy as np
import pytest

from sim.carry_board import settlement_series, snapshot, validate


def portfolio():
    first = int(np.datetime64("2024-12-31").astype("datetime64[D]").astype(int)) * 86400 - 28800
    times = first + 86400 * np.arange(4)
    days = np.zeros((4, 28))
    days[:, 0] = [80, 80, 91, 103]
    days[:, 1] = [80, 91, 103, 103]
    days[:, 13] = days[:, 1] - days[:, 0]
    days[:, 2] = days[:, 13]
    days[0, 5] = days[2, 5] = 1
    days[1, 6] = days[2, 6] = 1
    days[:, 17] = [80, 92, 91, 103]
    days[:, 18] = [92, 91, 103, 103]
    days[:, 19] = days[:, 18] - days[:, 17]
    days[0, 20] = days[1, 21] = 75
    paused = np.array([False, False, False, True])
    return days, paused, times


def test_realized_yesterday_gain_and_exit_equity_are_different_days():
    data = settlement_series(*portfolio())
    assert data["status"] == "ECTP"
    assert data["floating"] == {"1": 120000}
    assert data["hits"] == data["streak"] == 1
    assert data["cashHits"] == data["equityHits"] == 2
    assert data["years"][0]["hits"] == 0 and data["years"][1]["hits"] == 1
    assert data["years"][1]["cashHits"] == 2 and data["years"][0]["overnights"] == 1
    assert data["perHour"] == pytest.approx(23 / 96)
    assert data["worst"] == -1 and data["worstCash"] == 0


@pytest.mark.parametrize("row,column", [(0, 17), (0, 18), (0, 19), (0, 20), (1, 21), (3, 20), (3, 21)])
def test_unreconciled_overnight_exposure_is_rejected(row, column):
    days, paused, times = portfolio()
    days[row, column] += 1.0
    with pytest.raises(ValueError):
        settlement_series(days, paused, times)


def test_earlier_review_has_no_late_study(tmp_path):
    assert snapshot(tmp_path, 0) is None
    folder = tmp_path / "pressure-sizing-221"
    folder.mkdir()
    (folder / "proof.json").write_text("{}")
    assert snapshot(tmp_path, 1) is None
    validate(None)
