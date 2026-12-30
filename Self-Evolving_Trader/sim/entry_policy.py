from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .entry_timing import NAMES, SUMMARY
from .feedback import require

DAY = 86400
HOUR = 3600
EXCLUSIONS = (
    (),
    (),
    (3, 4, 5, 13, 14, 15, 16, 17, 18),
    (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 17, 19, 20, 21, 22),
    (),
)


@dataclass(frozen=True)
class Events:
    clock: np.ndarray
    maturity: np.ndarray
    features: np.ndarray
    active: np.ndarray
    outcomes: np.ndarray
    days: np.ndarray

    def prefix(self, n):
        return Events(
            *(
                v[:n]
                for v in (self.clock, self.maturity, self.features, self.active, self.outcomes, self.days)
            )
        )


def timing_events(sample, spec):
    stamps = sample["stamp"]
    x = sample["x"]
    y = sample["y"]
    active = sample["active"]
    finish = sample["finish"]
    maturity = sample["maturity"]
    require(
        len(stamps) > 0
        and np.all(np.diff(stamps) > 0)
        and np.all(stamps % HOUR == 0)
        and x.shape == (len(stamps), len(NAMES))
        and y.shape == (len(stamps), 3, len(SUMMARY))
        and active.shape == stamps.shape
        and active.dtype == np.bool_,
        "时点或学习记录异常",
    )
    days = (stamps + spec["偏移"]) // DAY * DAY - spec["偏移"]
    require(
        np.array_equal(days + 2 * DAY, finish) and np.array_equal(finish + DAY, maturity), "未按到期日隔离"
    )
    require(
        np.isfinite(y[:, :, 0]).all()
        and np.isfinite(y[:, :, 9][y[:, :, 0] == 0]).all()
        and not np.isinf(x).any(),
        "未结清样本或输入异常",
    )
    return Events(stamps, maturity, np.column_stack([x, active]), active, y, days)


def train_fold(events, begin, end, spec):
    require(
        (begin + spec["偏移"]) % DAY == 0 and begin < end <= begin + spec["校准天数"] * DAY, "校准时段有误"
    )
    query = np.flatnonzero((events.clock >= begin) & (events.clock < end))
    eligible = (events.maturity <= begin) & (events.clock >= begin - DAY * spec["训练上限"])
    result = np.full((len(query), len(EXCLUSIONS)), np.nan)
    checks = []
    require(len(EXCLUSIONS) == len(spec["模型"]), "模型数量变化")
    with threadpool_limits(limits=1):
        for k, omit in enumerate(EXCLUSIONS):
            wait = 2 if k == 1 else 1
            pair = eligible & (events.outcomes[:, 0, 0] == 0) & (events.outcomes[:, wait, 0] == 0)
            if k == 4:
                pair &= events.active
            rows = np.flatnonzero(pair)
            days, index, counts = np.unique(events.days[rows], return_inverse=True, return_counts=True)
            last = int(events.maturity[rows].max(initial=-1))
            accepted = (
                len(rows) >= spec["样本数"]
                and len(days) >= spec["活跃天数"]
                and days[0] <= begin - spec["预热天数"] * DAY
                and len(query) > 0
            )
            checks.append([begin, end, k, len(rows), len(days), last, len(query), int(accepted)])
            if not accepted:
                continue
            require(last <= begin <= events.clock[query[0]], "模型使用了未到期样本")
            weights = len(rows) / (len(days) * counts[index])
            np.testing.assert_allclose(np.bincount(index, weights=weights), len(rows) / len(days), rtol=1e-10)
            gain = events.outcomes[rows, wait, 9] - events.outcomes[rows, 0, 9]
            label = np.clip(gain, -spec["截断"], spec["截断"])
            features = np.delete(events.features, omit, axis=1) if omit else events.features
            estimator = HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=spec["学习率"],
                max_iter=spec["步数"],
                max_leaf_nodes=spec["叶子数"],
                min_samples_leaf=spec["叶子下限"],
                l2_regularization=spec["正则化"],
                random_state=spec["种子"],
                early_stopping=False,
            )
            estimator.fit(features[rows], label, sample_weight=weights)
            result[:, k] = estimator.predict(features[query])
    return query, result, checks


def pause_periods(stamps, trigger, allowed, delay):
    require(
        delay in (1, 3) and len(stamps) == len(trigger) == len(allowed) and np.all(np.diff(stamps) > 0),
        "等待区间不匹配",
    )
    blocked = np.zeros(len(stamps), dtype=bool)
    until = int(stamps[0]) - 1 if len(stamps) else -1
    for i, t in enumerate(stamps):
        if t > until and allowed[i] and trigger[i]:
            until = t + delay * HOUR
        blocked[i] = allowed[i] and t < until
    return blocked


def decisions(events, predictions, spec):
    stamps = events.clock
    require(predictions.shape == (len(stamps), 5) and not np.isinf(predictions).any(), "分段预测缺失或重复")
    threshold = spec["改进门槛"]
    full, three, price, interest, active = predictions.T
    wait = full > threshold
    prior = stamps - HOUR * spec["滞后"]
    at = np.searchsorted(stamps, prior)
    delayed = (stamps[at] == prior) & wait[at]
    flag = events.features[:, 4] > 0
    gates = (
        np.zeros_like(wait),
        wait,
        full > spec["加严门槛"],
        full > 0,
        wait,
        three > threshold,
        price > threshold,
        interest > threshold,
        full < -threshold,
        delayed,
        wait & flag,
        active > threshold,
    )
    require(len(gates) == len(spec["信号"]), "等待条件数不同")
    mask = np.stack(
        [
            pause_periods(stamps, v, events.active, 3 if i == 5 else 1) if i != 4 else v & events.active
            for i, v in enumerate(gates)
        ]
    )
    require(not mask[:, ~events.active].any() and not mask[0].any(), "暂停日和对照错误")
    return mask
