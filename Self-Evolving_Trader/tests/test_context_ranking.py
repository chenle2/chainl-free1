from __future__ import annotations

import numpy as np
import pytest

from sim.context_library import audit_grid, enrich, interval
from sim.matched_context import forward, metrics
from sim.opportunity_screen import (
    contexts,
    cutoffs,
    inspect_days,
    openings,
    select_candidates,
    top_signal,
)
from sim.rolling_scores import (
    feature_map,
    folds,
    infer,
    objectives,
    orientation,
    parameters,
    summary,
)

DAY = 86400


def example():
    n = 62
    time = np.arange(n) * 3600 + 1672588800
    x = np.ones((n, 60, 2, 5))
    x[:, :, :, 0] = 20 + np.arange(n * 60).reshape(n, 60, 1) / 1000
    bars = np.repeat(x[:, :, :, :1], 4, axis=3)
    market = np.ones((n, 2, 7))
    market[:, :, 2] = 0.0
    market[:, :, 4] = 0.001
    weights = np.tile([0.1, -0.1], (n, 1))
    mask = np.zeros((n, 2))
    pos = np.zeros((n, 2, 16))
    other = [np.ones((168 + n, 2, 6)) for _ in range(3)]
    return [
        time,
        x,
        bars,
        market,
        weights,
        mask,
        pos,
        other,
        [str(i) for i in range(16)],
        {"确认": 12, "偏移": 28800},
    ]


def test_decision_does_not_see_unfinished_hour_or_later_contract():
    sample = example()
    x, eligible, safe, names, groups = enrich(*sample)
    assert x.shape == (62, 2, 2, 70) and len(names) == 70 and len(groups) == 4
    sample[1][42, 12:] = 999.0
    sample[2][42, 12:] = np.nan
    for v in sample[:7]:
        v[43:] = 0
    for v in sample[7]:
        v[168 + 43 :] = np.nan
    altered = enrich(*sample)
    for before, after in zip((x, eligible, safe), altered[:3], strict=True):
        np.testing.assert_array_equal(before[:43], after[:43])
    ticks = 1672588800 + np.arange(74) * 3600
    assert interval(ticks, 28800) == slice(0, 72)
    ticks[55] += 3600
    with pytest.raises(ValueError):
        interval(ticks, 28800)


def test_failed_trade_is_never_a_realized_gain():
    pnl = np.zeros((48, 3))
    pnl[0] = [3.0, 15.0, 12.0]
    status = np.zeros_like(pnl)
    status[0, 1] = 1
    best, count = audit_grid(pnl, status, 10.0)
    np.testing.assert_array_equal(best, [12, 0])
    np.testing.assert_array_equal(count, [1, 0])
    y = objectives(np.stack([pnl, pnl]), np.stack([status, status]), 10, 48)
    assert y[0, 1] == -48 and y[0, 2] == 12
    assert pnl[0, 1] == 15


def test_matured_pairs_ignore_future_result_and_use_only_old_feature_distances():
    origin = 1672588800
    opened = origin + np.arange(290) * DAY
    closed = opened + 4 * 3600
    closed[92] = opened[160]
    gain = np.where(np.arange(290) % 3, 2.0, -1.0)
    x = np.random.default_rng(726).normal(size=(290, 70))
    direction = np.where(np.arange(290) % 2, 1, -1)
    cfg = {
        "测试起点": int(opened[120]),
        "隔离": 1,
        "更新": 28,
        "时间上限": 180,
        "训练下限": 60,
        "策略": list(range(5)),
        "近邻": 3,
        "小组权重": 1,
        "偏移": 28800,
        "正则化": 0.12,
    }
    base, links, checks = forward(x, opened, closed, direction, gain, cfg)
    assert all(closed[j] + DAY <= opened[i] and direction[i] == direction[j] for i, j, *_ in links)
    assert all(c[4] + DAY <= c[0] for c in checks)
    gain[120:] *= -1
    gain[92] *= -1
    alt, new, _ = forward(x, opened, closed, direction, gain, cfg)
    np.testing.assert_allclose(base[:148], alt[:148], equal_nan=True)
    assert [r[:3] for r in links] == [r[:3] for r in new]
    assert len(metrics(base[120:, 0], gain[120:] > 0)) == 5


def test_elapsed_windows_and_sufficient_statistics_equivalent_to_raw_fit():
    stamps = 1672588800 + np.arange(24 * 450) * 3600
    cfg = {"时区": 28800, "起点": 1704038400, "窗口": 360, "隔离": 1}
    assert all(stamps[b - 1] + 3600 + DAY <= stamps[c] for _, b, c, _ in folds(stamps, cfg))
    rng = np.random.default_rng(84)
    x = rng.normal(size=(144, 6, 70))
    mask = rng.random((144, 6)) > 0.1
    mask[20] = False
    labels = rng.normal(size=(144, 6, 12))
    scale = orientation(x, mask, [0.1, 0.5, 0.9])
    z = feature_map(x, *scale)
    direct = summary(z, labels, mask)
    slices = [summary(z[a:b], labels[a:b], mask[a:b]) for a, b in ((0, 52), (52, 144))]
    summed = [sum(row) for row in zip(*slices, strict=True)]
    beta = parameters(*direct[:3], 0.1)
    np.testing.assert_allclose(parameters(*summed[:3], 0.1), beta, atol=1e-10)
    assert infer(z, beta, x[:, :, 1]).shape == (144, 6, 10, 3)


def test_earliest_opening_spends_only_preceding_days_and_never_counts_blocked_orders():
    x = np.zeros((24 * 4, 40, 70))
    group = contexts(x, 0.015)
    v = np.tile(np.arange(40, dtype=float), (len(x), 1))
    excluded = np.zeros((len(x), 20), bool)
    excluded[:, 19] = True
    top, tickets = top_signal(v, group[0], excluded, 1)
    assert (tickets == 19).all()
    q = np.array([0.5, 0.99])
    early = cutoffs(top, q, 2, 44)
    top[48:] = 100
    late = cutoffs(top, q, 2, 44)
    np.testing.assert_array_equal(early[:3], late[:3])
    chosen = openings(top, tickets, late[:, 0], 3, 24)
    assert list(np.flatnonzero(chosen[:72])) == list(range(48, 72, 4))
    cash = np.zeros((2, len(x), 20, 2, 3))
    outcomes = np.zeros_like(cash, dtype=np.int8)
    cash[:, :, 18, 1, 1] = 4
    outcomes[1, 48, 18, 1, 1] = 1
    row = inspect_days(chosen, cash, outcomes, 1, 2, 3, 10, 4)
    assert row[1, 3] == 1 and row[1, 15] == 0 and row[0, 2] == 3 and row[0, 6] == 12
    ids, ok, _ = select_candidates(np.stack([row, row]), np.array([[1], [2]]), 1)
    assert ids == [] and not ok.any()
