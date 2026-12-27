from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .adaptive import normalized


@dataclass(frozen=True)
class EntryRanking:
    scores: np.ndarray
    count: int
    interval: int

    def select(self, first, lag):
        if self.scores.ndim != 2 or not np.isfinite(self.scores).all():
            raise ValueError("空头候选得分无效")
        if not 0 < self.count <= self.scores.shape[1] or self.interval < 1:
            raise ValueError("空头数量或调仓间隔无效")
        anchor = first - 1 - lag
        if lag < 1 or not 0 <= anchor < len(self.scores):
            raise ValueError("复核时点不在行情区间内")
        scores = normalized(self.scores)
        targets = np.zeros_like(scores)
        previous = np.zeros(scores.shape[1], dtype=bool)
        for row in range(anchor, len(targets), self.interval):
            rank = scores[row]
            if row > anchor:
                conservative = np.maximum(rank, scores[row - self.interval])
                rank = np.where(previous, rank, conservative)
            selected = np.argsort(rank, kind="stable")[: self.count]
            targets[row, selected] = -1.0 / self.count
            previous.fill(False)
            previous[selected] = True
        return targets


def configure(model):
    cycle = model.get("market_cycle", {})
    if "ranking" not in cycle or "entry_confirmation" in cycle:
        raise ValueError("需要尚未启用入选复核的空头排名模型")
    if cycle["stride"] < 1 or cycle["count"] < 4:
        raise ValueError("空头候选复核需要正数时间间隔且至少持有四个合约")
    return dict(model, market_cycle=dict(cycle, entry_confirmation=True))
