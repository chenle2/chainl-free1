from __future__ import annotations

import numpy as np

from .feedback import require


def choose(paths, first, lookback, lag, mode):
    require(paths.ndim == 3 and paths.shape[:2] == (4, 8), "执行环境数量错误")
    require(0 <= first <= paths.shape[2] and lookback > 0 and lag > 0 and 3 <= mode <= 8, "观察时点错误")
    end = first - lag
    begin = end - lookback
    if begin < 0:
        return 0, None
    history = paths[:, :, begin:end]
    require(np.isfinite(history).all(), "历史持仓结果缺失")
    delta = history - history[:1]
    gain = delta.sum(axis=2)
    adjusted = gain - np.maximum(0, delta.max(axis=2))
    if mode in (3, 7):
        scores = adjusted.min(axis=1)
    elif mode == 5:
        scores = gain.min(axis=1)
    elif mode == 6:
        scores = gain[:, 0]
    else:
        scores = gain.mean(axis=1)
    scores[np.abs(scores) < 1e-8] = 0.0
    if mode == 8:
        return int(np.argmin(scores)), scores
    if mode == 7:
        return 1 + int(np.argmax(scores[1:3])), scores
    return int(np.argmax(scores)), scores


def policy_book(paths, months, lookback, lag, mode):
    entries = []
    choices = []
    for t in months:
        picked, scores = choose(paths, t, lookback, lag, mode)
        choices.append(picked)
        values = [None] * 4 if scores is None else scores.tolist()
        entries.append(
            [
                t,
                t - lag - lookback if scores is not None else None,
                t - lag if scores is not None else None,
                *values,
                picked,
            ]
        )
    return np.array(choices, dtype=int), entries
