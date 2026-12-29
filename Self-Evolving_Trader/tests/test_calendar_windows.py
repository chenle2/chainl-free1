from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from sim.calendar_windows import full_months, pieces


def test_full_month_at_beijing_midnight_in_leap_year_and_split_market():
    first = int(datetime(2023, 12, 20, tzinfo=timezone.utc).timestamp())
    clock = first + np.arange(80 * 24) * 3600
    windows = full_months(clock, 8)
    assert [label for label, _, _ in windows] == ["2024-01", "2024-02"]
    assert windows[1][2] - windows[1][1] == 29 * 24
    _, a, b = windows[0]
    assert a == 12 * 24 - 8
    sections = list(pieces([12 * 24, 68 * 24], a, b))
    assert sections == [(0, 280, 288), (1, 0, 31 * 24 - 8)]
    with pytest.raises(ValueError, match="不连续"):
        full_months(np.delete(clock, 30), 8)
