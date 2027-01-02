from __future__ import annotations

import numpy as np

from .feedback import require

DAY = 86400
HOUR = 3600
INTERACTIONS = (
    (5, 7),
    (5, 8),
    (5, 6),
    (7, 8),
    (16, 19),
    (17, 20),
    (21, 25),
    (12, 15),
    (7, 28),
    (17, 28),
    (19, 35),
    (28, 32),
    (30, 35),
    (27, 41),
    (44, 28),
    (45, 21),
    (54, 19),
    (51, 19),
    (55, 28),
    (57, 62),
    (59, 60),
    (60, 8),
    (63, 28),
    (66, 7),
    (67, 25),
    (1, 25),
    (1, 28),
    (1, 52),
    (1, 68),
    (1, 69),
    (1, 15),
    (1, 19),
    (0, 25),
    (0, 61),
    (0, 20),
    (0, 8),
)


def folds(times, spec):
    offset = spec["时区"]
    require(
        len(times) > 24
        and np.all(np.diff(times) == HOUR)
        and (times[0] + offset) % DAY == 0
        and len(times) % 24 == 0,
        "整点时钟异常",
    )
    months = ((times + offset) // DAY).astype("datetime64[D]").astype("datetime64[M]")
    windows = []
    for label in np.unique(months):
        valid = np.flatnonzero(months == label)
        i = int(valid[0])
        if times[i] < spec["起点"]:
            continue
        start = times[i] - spec["窗口"] * DAY
        stop = times[i] - spec["隔离"] * DAY
        a = int(np.searchsorted(times, start))
        b = int(np.searchsorted(times, stop))
        require(
            0 <= a < b < i and times[b - 1] + HOUR <= stop < times[i] and (times[a] + offset) % DAY == 0,
            "训练时点不足",
        )
        windows.append((a, b, i, int(valid[-1]) + 1))
    return windows


def orientation(x, mask, quantiles):
    require(mask.shape == x.shape[:-1] and mask.any(), "缺少参考机会")
    sample = x[mask].astype(np.float64)
    center = np.zeros(sample.shape[-1])
    spread = np.zeros_like(center)
    for k in range(len(center)):
        xs = sample[:, k]
        valid = xs[np.isfinite(xs)]
        if len(valid) < 32:
            continue
        low, middle, high = np.quantile(valid, quantiles)
        center[k] = middle
        spread[k] = high - low
    return center, spread


def feature_map(x, center, spread):
    require(x.shape[-1] == len(center) == len(spread) and x.shape[-1] >= 70, "交易行为特征不全")
    z = np.divide(x - center, spread, out=np.zeros_like(x, dtype=np.float32), where=spread > 1e-10)
    np.nan_to_num(z, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(z, -3.0, 3.0, out=z)
    stat = np.stack([z[..., a] * z[..., b] for a, b in INTERACTIONS], axis=-1)
    return np.concatenate([np.ones_like(z[..., :1]), z, stat], axis=-1)


def objectives(net, status, goal, penalty):
    require(
        net.shape == status.shape and net.shape[0] == 2 and np.isin(status, [-2, -1, 0, 1, 2, 3]).all(),
        "回报状态错误",
    )
    require(np.isfinite(net[status == 0]).all() and not (status == -2).any(), "不得用不具备条件的方向训练")
    values = np.where(status == 0, net, np.where(status == -1, 0.0, -penalty))
    hit = (values >= goal).mean(0)
    left = (values <= -4).mean(0)
    return np.concatenate([values.mean(0), (values > 0).mean(0), hit - 0.25 * left, values.min(0)], axis=-1)


def summary(z, y, usable):
    require(z.shape[:-1] == y.shape[:-1] == usable.shape, "训练资料未对齐")
    count = usable.sum(axis=1)
    weights = np.repeat(1.0 / np.maximum(1, count), count)
    x = z[usable].astype(np.float64)
    a = x.T * weights
    return a @ x, a @ y[usable], int((count > 0).sum()), len(weights)


def parameters(g, b, exposure, ridge):
    dim = g.shape[0]
    columns = np.arange(dim)
    selectors = [
        columns <= 27,
        columns <= 43,
        (columns <= 27) | ((columns > 43) & (columns <= 57)),
        (columns <= 27) | ((columns > 57) & (columns <= 70)),
        columns <= 70,
        columns >= 0,
    ]
    solutions = np.zeros((dim, 9, 3))
    for k, mask in enumerate(selectors):
        matrix = g[np.ix_(mask, mask)].copy()
        index = np.arange(1, len(matrix))
        matrix[index, index] += exposure * ridge
        beta = np.linalg.solve(matrix, b[mask])
        solutions[mask, k, :] = beta[:, :3]
        if k == 5:
            solutions[mask, 6:, :] = beta[:, 3:].reshape(len(matrix), 3, 3)
    return solutions


def infer(z, beta, base):
    size = z.shape[:-1]
    values = (z.reshape(-1, z.shape[-1]) @ beta.reshape(z.shape[-1], -1)).reshape(*size, 9, 3)
    scores = np.empty((*size, 10, 3), dtype=np.float32)
    scores[..., 0, :] = base[..., None]
    scores[..., 1:, :] = values
    return scores
