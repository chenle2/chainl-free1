from __future__ import annotations

import numpy as np

from .feedback import require
from .realized_days import streak

KINDS = ("均无目标", "有意向均未成交", "无正收益", "有盈利但未达标", "至少一项达标", "存在未知")


def daily_ceiling(targets, trades, cash, status, goal):
    require(
        targets.ndim == 4
        and targets.shape[:2] == cash.shape == status.shape == trades.shape
        and targets.shape[2:] == (24, 2),
        "持仓或天数不匹配",
    )
    planned = (targets != 0).any(axis=(2, 3))
    require(not np.any((trades > 0) & ~planned), "无原始目标却成交")
    complete = status == 0
    require(
        np.isfinite(cash[complete]).all() and not np.any((trades == 0) & complete & (abs(cash) > 1e-7)),
        "无成交却出现结算或净额缺失",
    )
    count = planned.sum(0)
    fills = ((trades > 0) & complete).sum(0)
    gains = ((cash > 0) & complete).sum(0)
    hits = ((cash >= goal) & complete).sum(0)
    missing = (~complete).sum(0)
    amount = np.maximum(0, np.max(np.where(complete, cash, -np.inf), axis=0))
    phase = np.select([hits > 0, missing > 0, count == 0, fills == 0, gains == 0], [4, 5, 0, 1, 2], default=3)
    return phase, np.stack([count, fills, gains, hits, missing, amount], axis=1)


def coverage(stamps, phases, width, offset):
    require(
        len(stamps) == len(phases) >= width > 0
        and np.all(np.diff(stamps) == 86400)
        and np.all((stamps + offset) % 86400 == 0),
        "日期不连续",
    )
    groups = np.eye(len(KINDS), dtype=np.int64)[phases]
    windows = np.lib.stride_tricks.sliding_window_view(groups, width, axis=0).sum(-1)
    require((windows.sum(1) == width).all(), "窗口覆盖缺少一部分")
    goals = phases == 4
    potential = phases != 0
    hits, offset_hit = streak(goals)
    any_run, offset_potential = streak(potential)
    counts = groups.sum(0)
    full = windows[:, 4] == width
    months = ((stamps + offset) // 86400).astype("datetime64[D]").astype("datetime64[M]")
    valid = passed = possible = 0
    for month in np.unique(months):
        select = months == month
        dates = (
            (month + np.timedelta64(1, "M")).astype("datetime64[D]") - month.astype("datetime64[D]")
        ).astype(int)
        if select.sum() != dates:
            continue
        valid += 1
        possible += int(potential[select].all())
        passed += int(goals[select].all())
    metrics = [
        *counts,
        hits,
        int(stamps[offset_hit]) if hits else None,
        any_run,
        int(stamps[offset_potential]) if any_run else None,
        len(windows),
        int(full.sum()),
        int((windows[:, 0] > 0).sum()),
        int(windows[:, 4].max()),
        int(windows[:, 0].min()),
        valid,
        possible,
        passed,
    ]
    return metrics, windows
