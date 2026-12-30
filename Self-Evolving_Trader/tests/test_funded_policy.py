from __future__ import annotations

import numpy as np
import pytest

from sim.entry_policy import DAY, HOUR, Events
from sim.funded_policy import (
    actions,
    fit_segment,
    non_overlapping,
    ridge,
    training_targets,
)

SPEC = {
    "偏移": 28800,
    "校准天数": 28,
    "训练上限": 720,
    "跨度": 90,
    "最少样本": 50,
    "最少天": 35,
    "截断": 4,
    "约束": 0.2,
    "上界": 3,
    "门槛": 0.15,
    "加严": 0.35,
    "滞后": 168,
    "模型名": list(range(7)),
    "信号": list(range(13)),
}


def observations():
    n = 510
    days = 1672588800 + np.arange(n) // 2 * DAY
    clock = days + (np.arange(n) % 2) * HOUR
    x = np.zeros((n, 27), float)
    x[:, 0] = np.where(np.arange(n) % 7 >= 4, 1, -1)
    x[:, 1] = 1
    x[:, 14] = np.nan
    y = np.zeros((n, 3, 19))
    y[:, 1, 9] = -x[:, 0]
    event = Events(clock, days + 3 * DAY, x, np.ones(n, bool), y, days)
    ix = np.arange(0, n, 2)
    actual = np.zeros((len(ix), 3, 18))
    for k, d in enumerate((1, 2, 7)):
        actual[:, k, 1] = days[ix] + d * DAY
        actual[:, k, 2] = actual[:, k, 1] + DAY
        actual[:, k, 9] = x[ix, 0]
    return event, ix, actual


def test_maturity_depends_on_evaluation_day_and_on_entry_group():
    ev, ix, actual = observations()
    actual[36, 1, 0] = 2
    y, t = training_targets(ev, ev.clock[ix], ix, actual)
    assert np.isnan(y[72, 0]) and np.isnan(y[72, 3]) and np.isfinite(y[72, 4])
    assert np.isnan(y[73, 0]) and np.isfinite(y[73, 4])
    first = ev.days[320]
    query, estimate, stats = fit_segment(ev, y, t, first, first + 28 * DAY, SPEC)
    assert all(r[5] <= first for r in stats) and stats[2][3] < stats[0][3]
    assert (estimate[:, 0] * estimate[:, 3] < 0).all()
    y[t > first] = 8888
    earlier = ev.prefix(int(query[len(query) // 2]))
    _, other, _ = fit_segment(
        earlier, y[: len(earlier.clock)], t[: len(earlier.clock)], first, first + 28 * DAY, SPEC
    )
    np.testing.assert_array_equal(other, estimate[: len(other)])
    actual[2, 2, 2] -= HOUR
    with pytest.raises(ValueError, match="隔离"):
        training_targets(ev, ev.clock[ix], ix, actual)


def test_pause_applies_before_simulated_orders_and_old_decisions_are_preserved():
    ev, ix, _ = observations()
    clean = non_overlapping(ix, ev.days)
    assert np.all(np.diff(ev.days[clean]) == 2 * DAY)
    predicted = np.full((len(ev.clock), 7), 0.21)
    predicted[:20] = np.nan
    old = np.zeros(len(ev.clock), bool)
    old[1::15] = True
    masks = actions(ev, predicted, old, SPEC)
    np.testing.assert_array_equal(masks[7], old)
    assert masks[1, 20] and not masks[1, 21] and not masks[2].any()
    assert not masks[12, :34].any() and masks[12, 34]
    np.testing.assert_array_equal(actions(ev.prefix(250), predicted[:250], old[:250], SPEC), masks[:, :250])


def test_zero_spread_uses_training_mean_and_same_day_weight():
    x = np.ones((4, 3))
    y = np.array([1.0, 1.0, 1.0, -9.0])
    days = np.array([1, 1, 1, 2])
    estimates = ridge(x, y, days, np.zeros((2, 3)), SPEC)
    np.testing.assert_allclose(estimates, [-1.5, -1.5])
