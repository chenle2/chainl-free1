from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .early_cost import inventory
from .feedback import require


@dataclass(frozen=True)
class OpeningState:
    proposed: np.ndarray
    prior: np.ndarray
    opened_at: np.ndarray
    lifetime: np.ndarray
    priority: np.ndarray


def state_at(clock, events, candidates, sequence, delay):
    require(sequence.shape == candidates.shape and len(clock) == len(sequence), "开仓顺位不符")
    require((np.sort(sequence, axis=1) == np.arange(sequence.shape[1])).all(), "重复开仓顺位")
    decision = clock + delay * 60
    ids, _ = inventory(decision, events, sequence.shape[1])
    active = ids > 0
    times = np.r_[0, events[:, 0]][ids]
    age = decision[:, None] - times
    opened = np.searchsorted(decision, times)
    require(
        (times[active] < np.broadcast_to(decision[:, None], times.shape)[active]).all(), "未完成开仓被引用"
    )
    require(np.array_equal(decision[opened[active]], times[active]), "参考持仓入场不在调仓时点")
    return OpeningState(candidates != 0, active, opened, age, np.argsort(sequence, axis=1))


def reserve(state, normal, reduced, rule):
    require(1 <= rule <= 7 and reduced.shape == normal.shape == state.prior.shape, "递补规则异常")
    trigger = state.proposed & ~state.prior & (reduced < normal)
    held = state.prior & trigger[state.opened_at, np.arange(normal.shape[1])]
    if rule == 7:
        held &= state.lifetime < 3 * 3600
    targets = np.zeros_like(trigger)
    if rule in (2, 4, 5, 6, 7):
        targets |= trigger
    if rule in (3, 4, 5, 6, 7):
        targets |= held
    selected = state.priority.shape[1]
    limit = np.min(np.where(targets, state.priority, selected), axis=1, keepdims=True)
    block = state.priority > limit
    if rule == 5:
        block = (limit < selected) & ~targets
    allowed = normal if rule == 6 else reduced
    result = np.where(block, 0.0, allowed)
    require((result <= normal).all() and (result >= 0.0).all(), "递补额度超限")
    return result
