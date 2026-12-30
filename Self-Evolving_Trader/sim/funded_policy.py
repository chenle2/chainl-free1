from __future__ import annotations

import numpy as np

from .entry_policy import DAY, HOUR, pause_periods
from .feedback import require


def training_targets(events, clock, indices, effects):
    require(
        effects.shape[:2] == (len(indices), 3)
        and np.array_equal(clock, events.clock[indices])
        and np.all(np.diff(indices) > 0)
        and events.active[indices].all(),
        "成交标签错位",
    )
    n = len(events.clock)
    gain = np.full((n, 5), np.nan)
    available = np.full((n, 5), -1, dtype=np.int64)
    for j, pos in enumerate((1, 0, 2)):
        y = effects[:, pos]
        deadline = events.days[indices] + (2, 1, 7)[j] * DAY
        require(
            np.array_equal(y[:, 1], deadline) and np.array_equal(y[:, 2], deadline + DAY), "标签未按时隔离"
        )
        complete = y[:, 0] == 0
        require(np.isfinite(y[complete, 9]).all(), "成熟标签缺净值")
        gain[indices[complete], j] = y[complete, 9]
        available[indices, j] = y[:, 2].astype(np.int64)
    ready = (events.outcomes[:, :2, 0] == 0).all(1)
    delay = events.outcomes[:, 1, 9] - events.outcomes[:, 0, 9]
    available[:, 4] = events.maturity
    gain[ready, 4] = delay[ready]
    pair = indices[np.isfinite(gain[indices, 0])]
    gain[pair, 3] = gain[pair, 4]
    available[pair, 3] = available[pair, 4]
    return gain, available


def non_overlapping(indices, dates):
    accepted = []
    minimum = None
    for k in indices:
        if minimum is None or dates[k] >= minimum:
            accepted.append(k)
            minimum = dates[k] + 2 * DAY
    return np.array(accepted, dtype=np.int64)


def ridge(train, goal, dates, query, spec):
    require(
        len(train) == len(dates) == len(goal) > 0
        and train.shape[1] == query.shape[1]
        and np.isfinite(goal).all(),
        "训练样本不匹配",
    )
    unique, idx, counts = np.unique(dates, return_inverse=True, return_counts=True)
    weights = 1 / (len(unique) * counts[idx])
    np.testing.assert_allclose(np.bincount(idx, weights), 1 / len(unique), atol=1e-12, rtol=0)
    finite = np.isfinite(train).any(0)
    train = train[:, finite]
    query = query[:, finite]
    low, center, high = np.nanpercentile(train, [25, 50, 75], axis=0)
    span = high - low
    keep = span > 1e-8

    def scale(x):
        transformed = (x[:, keep] - center[keep]) / span[keep]
        return np.clip(np.where(np.isfinite(transformed), transformed, 0), -spec["上界"], spec["上界"])

    x = scale(train)
    y = np.clip(goal, -spec["截断"], spec["截断"])
    base_x = weights @ x
    base_y = weights @ y
    residual = x - base_x
    gram = (residual.T * weights) @ residual
    beta = np.linalg.solve(gram + np.eye(gram.shape[0]) * spec["约束"], residual.T @ (weights * (y - base_y)))
    contributions = np.ascontiguousarray((scale(query) - base_x) * beta)
    estimate = contributions.sum(axis=1) + base_y
    require(np.isfinite(estimate).all(), "学习模型产生无效预测")
    return estimate


def fit_segment(events, gain, available, begin, end, spec):
    require(
        (begin + spec["偏移"]) % DAY == 0 and begin < end <= begin + spec["校准天数"] * DAY, "预测日程错误"
    )
    clock = events.clock
    query = np.flatnonzero((clock >= begin) & (clock < end))
    ans = np.full((len(query), len(spec["模型名"])), np.nan)
    rows = []
    for k, j in enumerate((0, 1, 2, 3, 4, 0, 0)):
        valid = (
            np.isfinite(gain[:, j]) & (available[:, j] <= begin) & (clock >= begin - spec["训练上限"] * DAY)
        )
        train = np.flatnonzero(valid)
        if k == 5:
            train = non_overlapping(train, events.days)
        dates = events.days[train]
        last = int(available[train, j].max(initial=-1))
        distinct = len(np.unique(dates))
        ready = (
            len(train) >= spec["最少样本"]
            and distinct >= spec["最少天"]
            and begin - dates[0] >= spec["跨度"] * DAY
            and len(query) > 0
        )
        rows.append([begin, end, k, len(train), distinct, last, len(query), int(ready)])
        if not ready:
            continue
        require(last <= begin and np.all(available[train, j] > clock[train]), "使用未到期信息")
        x = events.features
        if k == 6:
            x = np.delete(x, [3, 4, 5, 13, 14, 15, 16, 17, 18], axis=1)
        ans[:, k] = ridge(x[train], gain[train, j], dates, x[query], spec)
    return query, ans, rows


def actions(events, forecast, prior, spec):
    clock = events.clock
    require(
        forecast.shape == (len(clock), 7) and prior.shape == clock.shape and prior.dtype == np.bool_,
        "预测维度有误",
    )
    limit = spec["门槛"]
    primary, today, week, aligned, restart, sparse, volume = forecast.T
    skip = primary > limit
    target = clock - spec["滞后"] * HOUR
    lookup = np.searchsorted(clock, target)
    shifted = skip[lookup] & (clock[lookup] == target)
    modes = (
        np.zeros_like(skip),
        skip,
        primary > spec["加严"],
        primary > 0,
        skip & (today > 0),
        skip & (week > 0),
        aligned > limit,
        prior,
        restart > limit,
        sparse > limit,
        today > limit,
        volume > limit,
        shifted,
    )
    require(len(modes) == len(spec["信号"]) and not prior[~events.active].any(), "历史开仓决策错误")
    mask = np.stack([pause_periods(clock, x, events.active, 1) if i != 7 else x for i, x in enumerate(modes)])
    require(not mask[0].any() and not mask[:, ~events.active].any(), "原始或停开日发生变化")
    return mask
