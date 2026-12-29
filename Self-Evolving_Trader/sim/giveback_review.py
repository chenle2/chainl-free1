from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .feedback import require


def cross_section(block, h, minute, col, side, n, minimum):
    end = h * 60 + minute + 1
    first = end - n - 1
    if first < 0:
        return None
    index = first // 60
    head = first % 60
    tape = block["tape"][index : h + 1]
    names = block["symbols"][index : h + 1]
    data = tape.reshape(-1, tape.shape[2], 5)[head : head + n + 1]
    prices = data[:, :, 0]
    ok = (names == names[-1]).all(0) & np.isfinite(prices).all(0) & (prices > 0).all(0)
    if ok.sum() < minimum or not ok[col]:
        return None
    move = side * np.log(prices[-1, ok] / prices[0, ok])
    coin = side * np.log(prices[-1, col] / prices[0, col])
    market = float(np.median(move))
    volume = data[1:, :, 3:5].sum(0)
    gross = volume.sum(1)
    if not np.isfinite(gross[col]) or gross[col] <= 0:
        return None
    active = side * (volume[col, 1] - volume[col, 0]) / gross[col]
    prior = end - 2 * n
    relative = None
    if prior >= 0 and (block["symbols"][prior // 60 : h + 1, col] == names[-1, col]).all():
        begin = prior // 60
        base = block["tape"][begin : h + 1, :, col, 3:5].reshape(-1, 2)
        average = base[prior % 60 : prior % 60 + n].sum()
        if average > 0 and np.isfinite(average):
            relative = float(gross[col] / average)
    return [float(coin), market, float(coin - market), float(active), relative]


def guard_actions(short, long):
    if short is None:
        return [False, True] + [False] * 8
    _, market, relative, active, _ = short
    weak = relative < 0
    against = active < 0
    broad = market < 0
    all_bad = weak and against and broad
    both = all_bad and long is not None and max(long[1:4]) < 0
    return [
        False,
        True,
        all_bad,
        weak,
        against,
        broad,
        weak and against,
        broad and against,
        both,
        min(short[1:4]) > 0,
    ]


@dataclass
class Evidence:
    start: int
    end: int
    known: int
    score: float
    key: str


@dataclass
class History:
    basis: list = field(default_factory=list)
    support: int = 0
    against: int = 0
    result: float = 0.0
    until: int = 0

    def admit(self, item):
        require(item.start <= item.end <= item.known, "结果早于真实结束时间")
        if item.start < self.until:
            return False
        self.until = item.end
        self.basis.append(item.key)
        self.support += int(item.score > 1e-9)
        self.against += int(item.score < -1e-9)
        self.result += item.score
        return True

    def status(self, spec):
        count = len(self.basis)
        mean = self.result / count if count else 0.0
        if self.against - self.support >= spec["停用差"]:
            return "暂停", mean
        if count < spec["样本"]:
            return "待验证", mean
        if self.support - self.against >= spec["正例差"] and mean > spec["最低基点"]:
            return "候选", mean
        return "有争议", mean
