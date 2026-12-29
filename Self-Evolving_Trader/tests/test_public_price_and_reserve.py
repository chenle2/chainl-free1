from __future__ import annotations

import numpy as np
import pytest

from sim.mark_integrity import missing_runs, reconcile, valid_price
from sim.shadow_reserve import impact, known_totals, paused_days, restrict_hours


def test_disappearing_mark_prices_are_never_replaced_by_last_trades():
    stamps = np.arange(6) * 60
    bars = np.tile([1.0, 1.20, 0.91, 1.04], (6, 1))
    true = [[int(t) * 1000, 1, 1.2, 0.91, 1.04, 10, int(t) * 1000 + 59999] for t in stamps]
    marks = bars.copy()
    marks[2:4] = np.nan
    assert missing_runs(stamps, ~valid_price(marks)) == [(120, 180, 2)]
    result = reconcile(stamps, marks, bars[:, 3], true[:2] + true[4:], true)
    assert result[2] == [120, 0, 0, 0, None, 1, True]
    assert result[0] == [0, 1, 1, 1, True, 1, True]
    assert np.isnan(marks[2:4]).all()
    with pytest.raises(ValueError):
        reconcile(stamps, marks, bars[:, 3], true + [true[0]], true)


def test_reference_governor_uses_only_available_reference_paths_and_can_resume():
    net = -np.ones((120, 2))
    earlier, score = paused_days(net, [30, 90], 1, 0)
    assert not earlier[1, :91].any() and earlier[1, 91:].all()
    assert np.allclose(score[91], [-30, -30, -90, -90])
    net[95] = [200, 200]
    changed, other = paused_days(net, [30, 90], 1, 0)
    np.testing.assert_array_equal(earlier[:, :97], changed[:, :97])
    np.testing.assert_array_equal(score[:97], other[:97])
    assert not changed[1, 97:].any()
    net[0, 1] = np.nan
    masks, _ = paused_days(net, [30, 90], 1, 0)
    assert not masks[:, 91].any() and masks[1, 92]
    assert np.isnan(known_totals(net, 90, 1, 7)[:98]).all()
    assert impact(np.array([2.0, -4.0, np.nan, 5.0]), np.array([True, True, True, False])) == [
        3,
        1,
        1,
        1,
        2,
        4,
        2,
    ]


def test_shadow_suspension_preserves_observed_time_and_never_adds_permission():
    clock = np.arange(72) * 3600
    latent = np.ones((72, 3))
    latent[42:, :2] = 0
    decisions = np.array([True, False])
    frozen = restrict_hours(clock, np.array([16, 40]) * 3600, decisions, 28800, latent)
    assert frozen.shape == latent.shape and not frozen[16:40].any()
    np.testing.assert_array_equal(frozen[40:], latent[40:])
    assert np.all(latent >= frozen) and not frozen.flags.writeable
