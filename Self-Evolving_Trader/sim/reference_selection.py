from __future__ import annotations

import numpy as np

from .feedback import require


def choice(values):
    allowed = np.any(np.isfinite(values) & (values > 0), axis=0)
    return np.where(allowed, np.argmax(np.where(np.isfinite(values), values, -np.inf), axis=0), -1)


def window_sum(values, end, length):
    require(length > 0 and end.min() >= length and end.max() <= values.shape[-1], "历史资料未覆盖完整区间")
    running = np.cumsum(values, axis=-1)
    prefix = np.zeros((*running.shape[:-1], 1), dtype=running.dtype)
    totals = np.concatenate([prefix, running], axis=-1)
    return totals[..., end] - totals[..., end - length]


def selection_matrix(stamps, values, valid, traded, base, spec):
    require(
        valid.dtype == np.bool_
        and traded.dtype == np.bool_
        and values.shape == valid.shape == traded.shape
        and values.ndim == 3
        and values.shape[1] == 2
        and len(stamps) == values.shape[2]
        and 0 <= base < len(values),
        "策略及状态宽度错误",
    )
    require(np.all(np.diff(stamps) == 86400) and np.isfinite(values[valid]).all(), "结算序列异常")
    first = spec["先前记录"]
    embargo = spec["隔离"]
    small, large = spec["窗口"]
    ids = np.arange(first, len(stamps))
    end = ids - embargo
    require(
        len(end) > 0 and embargo >= 1 and np.all(stamps[end - 1] + 86400 <= stamps[ids] - embargo * 86400),
        "结果尚未到期",
    )
    net = np.where(valid, values, 0.0)
    samples = window_sum(valid, end, large)
    active = window_sum(traded & valid, end, large)
    eligible = (samples == large).all(1) & (active >= spec["最低活跃天"]).all(1)
    near = window_sum(net, end, small) / small
    far = window_sum(net, end, large) / large
    combined = np.minimum(near, far)
    score = np.where(eligible, combined.min(1), -np.inf)
    interrupt = (samples[base, 1] == large) & (near[base, 1] <= 0) & (far[base, 1] <= 0)
    choices = np.full((len(spec["规则"]), len(end)), base, dtype=np.int64)
    best = choice(score)
    pressure = choice(np.where(eligible, combined[:, 1], -np.inf))
    broad = choice(np.where(eligible, far.min(1), -np.inf))
    stronger = (near > near[base]).all(1) & (far > far[base]).all(1)
    improved = choice(np.where(stronger, score, -np.inf))
    days = (stamps[ids] + spec["时间偏移"]) // 86400
    monday = np.arange(len(ids)) - (days + 3) % 7
    last = np.where(monday >= 0, best[np.maximum(0, monday)], -1)
    for j, policy in enumerate((None, None, best, pressure, None, last, broad, improved)):
        if j == 1:
            choices[j, interrupt] = -1
        elif j == 4:
            choices[j] = best
        elif policy is not None:
            choices[j, interrupt] = policy[interrupt]
    return choices, interrupt, near, far, eligible


def routed_signals(clock, stamps, selected, choices, offset):
    require(
        len(stamps) == len(selected) == choices.shape[1]
        and choices.shape[2:] == (24, 2)
        and (stamps[0] + offset) % 86400 == 0
        and np.all(np.diff(stamps) == 86400),
        "日期与候选对照错误",
    )
    require(np.all((selected >= -1) & (selected < len(choices))), "策略索引越界")
    day = (clock - stamps[0]) // 86400
    hour = (clock + offset) // 3600 % 24
    targets = np.zeros((len(clock), 2), dtype=np.int64)
    valid = np.flatnonzero((day >= 0) & (day < len(stamps)))
    active = valid[selected[day[valid]] >= 0]
    targets[active] = choices[selected[day[active]], day[active], hour[active]]
    require(not np.any((targets[:, 0] != 0) & (abs(targets[:, 0]) == abs(targets[:, 1]))), "合约重复入场")
    targets.setflags(write=False)
    return targets


def fixed_contribution(paths, states, mode, reference):
    require(
        paths.shape == states.shape and paths.ndim == 2 and paths.shape[1] == len(mode) == len(reference),
        "评估时点不同",
    )
    dates = np.arange(len(mode))

    def net(label):
        numbers = paths[np.maximum(0, label), dates]
        valid = states[np.maximum(0, label), dates] == 0
        return np.where(label < 0, 0.0, np.where(valid, numbers, np.nan))

    delta = net(mode) - net(reference)
    require(not np.any(abs(delta[mode == reference]) > 1e-7), "未切换却记入增量")
    return delta
