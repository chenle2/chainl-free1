from __future__ import annotations

import numpy as np
import pytest

from sim.exit_attribution import split_change
from sim.exit_contrast import contrast, outcome


def day(start, net, hit):
    a = np.zeros(17)
    a[[0, 1, 2, 3, 4, 12, 13]] = [start, start + net, net + 0.2, 0.4, -0.2, hit, net]
    return a


def test_higher_trigger_can_change_the_next_days_exposure_without_a_direct_effect():
    base = np.stack([day(80, 9.9, 1), day(89.9, -4, 0), day(85.9, 10, 1)])
    candidate = np.stack([day(80, 10.6, 1), day(90.6, -4.2, 0), day(86.4, 9.8, 1)])
    parts = contrast(base, candidate, 80, 10)
    assert parts[1:6] == [1, 1, 1, 1, 1]
    assert parts[6] == pytest.approx(0.3)
    assert sum(parts[-3:]) == pytest.approx(parts[6])
    result = split_change(base[1], candidate[1], base[1], candidate[1])
    assert result[7] == 0 and result[8] == pytest.approx(-0.2) and not result[9]
    assert outcome(candidate, 10)[1:5].tolist() == [1, 1, 2, 1]
    candidate[1, 0] = 100.0
    with pytest.raises((ValueError, AssertionError)):
        contrast(base, candidate, 80, 10)


def test_identical_daily_opening_prevents_fictitious_compounding_credit():
    first = day(80, 9.92, 1)
    other = day(80, 10.60, 1)
    result = split_change(first, other, other, first)
    assert result[7] == pytest.approx(0.68) and result[8] == 0 and result[9]
    with pytest.raises(ValueError):
        split_change(first, other, first, first)
