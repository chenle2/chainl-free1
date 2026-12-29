from __future__ import annotations

import numpy as np
import pytest

from sim.daily_loss_review import loss_scene
from sim.loss_state import before_loss, context, decisions, fit


def test_holdout_rows_do_not_change_the_risk_at_the_first_loss_hour():
    times = np.arange(540) * 86400
    signals = np.column_stack([np.sin(times / (86400 * (i + 2))) for i in range(18)])
    diff = signals[:, 1] / 10 - 0.03
    mask = np.ones(len(times), dtype=bool)
    cfg = {
        "模型天数": 365,
        "隔离日": 1,
        "样本数": 60,
        "正则": 60,
        "预测阈值": 0,
        "低峰值": 0.005,
        "风险阈值": 0.02,
    }
    cut = times[500]
    model = fit(times, signals, diff, mask, cut, cfg)
    diff[499:] = 250
    signals[499:] = 1
    retest = fit(times, signals, diff, mask, cut, cfg)
    assert model.size == 365 and model.known == cut - 86400
    np.testing.assert_array_equal(model.coefficient, retest.coefficient)
    assert fit(times, signals, diff, mask, times[60], cfg) is None
    prior = np.array([0.2, 2.1, -0.5, 0.04, 0.0, 1.0, 0.0, 50.0, 0.0])
    x = before_loss(80.0, prior, np.zeros(6), 7)
    assert decisions(x, model, cfg)[0][2]
    prior[0] = 2.0
    assert not decisions(before_loss(80.0, prior, np.zeros(6), 7), model, cfg)[0][2]


def test_partial_current_hour_never_changes_preceding_conditions():
    stamps = np.arange(96) * 3600
    prices = np.exp(np.arange(96)[:, None] * np.linspace(-0.003, 0.002, 20))
    names = np.tile(np.arange(20), (96, 1))
    before = context(stamps, prices, names, 70)
    prices[69:, :10] *= 17
    np.testing.assert_array_equal(before, context(stamps, prices, names, 70))
    names[65:, :10] += 50
    assert np.isnan(context(stamps, prices, names, 70)).all()


def test_first_loss_trigger_can_give_up_a_positive_close():
    a, b = np.zeros((2, 17))
    a[[0, 1, 2, 5, 13]] = [80, 85, 5, 1, 5]
    b[[0, 1, 2, 5, 13]] = [80, 76, -4, 1, -4]
    assert loss_scene(a, b, 5.0) == "错过后续盈利"
    assert loss_scene(b, a, 0.0) == "保留原有利润"
    b[0] = 79
    with pytest.raises(ValueError):
        loss_scene(a, b, 5.0)
