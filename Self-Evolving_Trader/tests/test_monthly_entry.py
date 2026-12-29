from __future__ import annotations

import numpy as np
import pytest

from sim.monthly_entry import Trades, factors, fit
from sim.paired_positions import paired
from sim.paired_resampling import block_weights, bounds


def test_monthly_model_uses_only_mature_prior_closes_and_shared_entry_weight():
    raw = Trades(
        np.array([0, 1, 1, 1, 2, 2]),
        np.array([0, 3, 3, 5, 10, 12]),
        np.array([2, 6, 7, 10, 11, 13]),
        np.array([-0.01, 0.02, 0.06, -0.6, 0.99, -0.99]),
        np.array([[0, np.nan], [1, 0], [2, 1], [200, -15], [400, 400], [-1000, 75]]),
    )
    config = (2, 11, 2, 2, 3, 0.25, 4.0, 0.12)
    source = fit(raw, *config, False)
    assert source.count == 3 and source.latest == 7
    np.testing.assert_allclose(source.average, [0.75, 0.5])
    prediction = source.estimate(np.array([[0, 0.5], [2, 0.5]]))
    assert prediction[1] > prediction[0]
    raw.returns[3:] = -10000
    raw.inputs[3:] = np.nan
    updated = fit(raw, *config, False)
    np.testing.assert_array_equal(source.coef, updated.coef)
    assert fit(raw, 2, 11, 1, 2, 3, 0.25, 4, 0.12, False) is None
    assert fit(raw, *config, True).intercept != pytest.approx(updated.intercept)


def test_factors_respect_decision_minute_and_historical_interest():
    n, count = 34, 3
    target = np.full((n, count), -0.20)
    tape = np.ones((n, 60, count, 5))
    tape[:, :, :, 0] = np.arange(100, 100 + n)[:, None, None]
    ratios = np.arange((n + 24) * count * 6).reshape(n + 24, count, 6).astype(float)
    values, labels, split = factors(target, tape, ratios, 12)
    assert labels[split] == "持仓量变化6"
    assert values[-1, 0, split] == ratios[-1, 0, 0] - ratios[-7, 0, 0]
    tape[-1, 12:] = 1e8
    assert np.allclose(values, factors(target, tape, ratios, 12)[0], equal_nan=True)
    tape[-1, 11] = 2
    assert not np.allclose(values, factors(target, tape, ratios, 12)[0], equal_nan=True)
    with pytest.raises(ValueError, match="持仓历史"):
        factors(target, tape, ratios[:-1], 12)


def record(start, old, new):
    row = {"开仓": start, "币种": "A", "增量": new[2] - old[2]}
    for key, (qty, finish, net) in (("原", old), ("新", new)):
        row.update(
            {
                key + "数量": qty,
                key + "离场": finish,
                key + "净额": net,
                key + "毛收益": net + 0.1,
                key + "手续费": 0.08,
                key + "资金费": 0.02,
            }
        )
    return row


def test_one_to_many_episodes_count_net_changes_once():
    absent = (0, 0, 0)
    trades = [
        record(0, absent, (-10, 30, 2)),
        record(10, (-10, 15, -1), absent),
        record(12, (5, 18, -2), absent),
        record(20, (-10, 30, 1), absent),
        record(30, absent, (-10, 38, -1)),
        record(40, (-10, 60, 3), (-10, 45, 2)),
    ]
    events = paired(trades)
    assert len(events) == 4 and sum(row[-1] for row in events) == pytest.approx(2)
    assert {r[4] for r in events} == {"多次进出", "取消持仓", "新增持仓", "提前退出"}
    trades[0]["新净额"] = 4
    with pytest.raises(ValueError, match="持仓明细"):
        paired(trades)


def test_joint_resampling_respects_years_and_inactive_policies():
    w = block_weights([9, 11], 4, 120, np.random.default_rng(321))
    assert (w[:, :9].sum(axis=1) == 9).all() and (w[:, 9:].sum(axis=1) == 11).all()
    v = np.arange(20, dtype=float)
    series = np.column_stack([v, -v, v * 0, v])
    single, joint, threshold = bounds(series, [9, 11], 4, 120, 321, 0.95)
    assert threshold > 0 and np.all(joint <= single + 1e-12)
    assert joint[0] == pytest.approx(joint[3])
    assert joint[2] == 0 and single[2] == 0
    with pytest.raises(ValueError, match="抽样参数"):
        block_weights([5, 7], 6, 10, np.random.default_rng(1))
