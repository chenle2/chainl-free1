from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .feedback import require

DAY = 86400


def transform(x, training):
    measured = np.isfinite(x[training]).sum(0) >= 10
    subset = x[:, measured].astype(float)
    low, median, high = np.nanpercentile(subset[training], [25, 50, 75], axis=0)
    width = high - low
    stable = width > 1e-8
    value = (subset[:, stable] - median[stable]) / width[stable]
    z = np.clip(np.nan_to_num(value, nan=0.0), -4, 4)
    source = np.flatnonzero(measured)[stable]
    return z, source


def neighbors(x, direction, opened, closed, training, query, count, embargo):
    chosen = []
    for i in query:
        eligible = training[(direction[training] == direction[i]) & (closed[training] + embargo <= opened[i])]
        if not len(eligible):
            continue
        distances = np.sqrt(np.mean((x[eligible] - x[i]) ** 2, axis=1))
        ranks = np.argsort(distances, kind="stable")[:count]
        chosen.extend((i, int(eligible[j]), r + 1, float(distances[j])) for r, j in enumerate(ranks))
    return chosen


def forward(x, opened, closed, direction, gain, spec):
    require(
        x.ndim == 2
        and len(x) == len(opened) == len(closed) == len(direction) == len(gain)
        and np.all(np.diff(opened) >= 0)
        and np.all(opened <= closed)
        and np.isfinite(gain).all(),
        "成交时间无效",
    )
    start = spec["测试起点"]
    embargo = DAY * spec["隔离"]
    cadence = DAY * spec["更新"]
    valid = gain > 0
    forecasts = np.full((len(opened), len(spec["策略"])), np.nan)
    pairs = []
    certificates = []
    with threadpool_limits(limits=1):
        for cut in range(start, int(opened[-1]) + 1, cadence):
            train = np.flatnonzero((closed + embargo <= cut) & (opened >= cut - DAY * spec["时间上限"]))
            query = np.flatnonzero((opened >= cut) & (opened < cut + cadence))
            if len(train) < spec["训练下限"] or not len(query) or np.unique(valid[train]).size != 2:
                continue
            z, attributes = transform(x, train)
            require(
                len(attributes) > 0 and closed[train].max() + embargo <= opened[query].min(), "未完成隔离"
            )
            fixed = attributes < 27
            blocks = (
                fixed,
                fixed | ((attributes >= 27) & (attributes < 43)),
                fixed | ((attributes >= 43) & (attributes < 57)),
                fixed | (attributes >= 57),
                attributes >= 0,
            )
            matches = neighbors(z[:, fixed], direction, opened, closed, train, query, spec["近邻"], embargo)
            dates = (opened[train] + spec["偏移"]) // DAY
            _, ids, sizes = np.unique(dates, return_inverse=True, return_counts=True)
            weights = spec["小组权重"] / sizes[ids]
            for k, include in enumerate(blocks):
                model = LogisticRegression(C=spec["正则化"], max_iter=240, tol=1e-8, solver="lbfgs")
                features = z[:, include]
                model.fit(features[train], valid[train], sample_weight=weights)
                forecasts[query, k] = model.predict_proba(features[query])[:, 1]
                certificates.append(
                    [
                        cut,
                        k,
                        len(train),
                        len(query),
                        int(closed[train].max()),
                        int(include.sum()),
                        int(model.n_iter_.max()),
                    ]
                )
            for i, j, rank, distance in matches:
                contribution = (z[i] - z[j]) * model.coef_[0]
                new = np.where(attributes >= 27, abs(contribution), 0)
                winner = int(np.argmax(new))
                pairs.append(
                    (
                        i,
                        j,
                        rank,
                        distance,
                        int(attributes[winner]) if new[winner] > 0 else -1,
                        float(contribution[winner]) if new[winner] > 0 else 0.0,
                    )
                )
    return forecasts, pairs, certificates


def metrics(score, target):
    require(
        score.ndim == 1
        and len(score) == len(target) > 0
        and np.isfinite(score).all()
        and ((score >= 0) & (score <= 1)).all(),
        "概率记录异常",
    )
    p = np.clip(score, 1e-8, 1 - 1e-8)
    return [
        len(score),
        int(target.sum()),
        float(-np.mean(np.where(target, np.log(p), np.log1p(-p)))),
        float(np.mean((score - target) ** 2)),
        float(np.mean((score >= 0.5) == target)),
    ]
