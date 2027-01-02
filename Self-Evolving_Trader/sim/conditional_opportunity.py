from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .feedback import require


def blocks(stamp, spec):
    offset = spec["偏移"]
    require(
        len(stamp) % 24 == 0 and np.all(np.diff(stamp) == 3600) and (stamp[0] + offset) % 86400 == 0,
        "时钟未对齐",
    )
    dt = ((stamp + offset) // 86400).astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)
    keep = np.flatnonzero(stamp >= spec["起点"])
    group = (dt[keep] - dt[keep[0]]) // spec["间隔"]
    output = []
    for k in np.unique(group):
        part = keep[group == k]
        first = int(part[0])
        end = int(part[-1] + 1)
        stop = first - 24 * spec["隔离"]
        begin = stop - spec["训练天"] * 24
        require(
            0 <= begin < stop < first < end
            and stamp[stop - 1] + 3600 <= stamp[first] - 86400
            and first % 24 == 0,
            "训练结果尚未到期",
        )
        output.append((begin, stop, first, end))
    return output


def outcomes(value, status, eligible, spec):
    require(
        value.shape == status.shape and value.shape[0] == 2 and value.shape[1:-1] == eligible.shape,
        "预测标签形状变化",
    )
    require(
        np.isin(status, [-2, -1, 0, 1, 2, 3]).all() and np.isfinite(value[status == 0]).all(), "标签状态错误"
    )
    require(not np.any(status[:, eligible] == -2), "未开放方向进入模型")
    raw = np.where(status > 0, -spec["惩罚"], np.where(status == 0, value, 0.0))
    low, high = spec["截断"]
    net = np.clip(raw, low, high).mean(0)
    count = eligible.sum(1)
    mean = (net * eligible[:, :, None]).sum(1) / np.maximum(count[:, None], 1)
    relative = net - mean[:, None, :]
    good = (raw > 0).mean(0)
    extreme = np.where(
        raw >= spec["目标"], spec["目标"], np.where(raw <= -spec["日损"], -spec["日损"], 0.0)
    ).mean(0)
    return np.stack([net, relative, good, extreme], axis=-1).astype(np.float32)


def fit(features, desired, mask, bounds, params, kind, horizon):
    start, end, cut, last = bounds
    require(end + 24 <= cut and len(features) >= last and kind in range(8), "不能使用未到期结果")
    width = features.shape[-1] if kind % 2 else 27
    allowed = mask[start:end]
    counts = allowed.sum(1)
    x = features[start:end, :, :width][allowed]
    y = desired[start:end, :, horizon, kind // 2][allowed]
    weight = np.repeat(1.0 / np.maximum(1, counts), counts)
    require(np.isclose(weight.sum(), (counts > 0).sum()) and np.isfinite(y).all(), "样本对应关系异常")
    model = HistGradientBoostingRegressor(**params)
    with threadpool_limits(limits=1):
        model.fit(x, y, sample_weight=weight)
    return model, width, len(x)


def predict(model, dimension, x, mask):
    values = np.full(mask.shape, np.nan, dtype=np.float32)
    if mask.any():
        with threadpool_limits(limits=1):
            values[mask] = model.predict(x[:, :, :dimension][mask])
    require(np.isfinite(values[mask]).all(), "模型漏报")
    return values


def strongest(predictions, active):
    require(predictions.shape == active.shape and np.isfinite(predictions[active]).all(), "选择依据不齐")
    choice = np.argmax(np.where(active, predictions, -np.inf), axis=1)
    return np.where(active.any(1), choice, -1)
