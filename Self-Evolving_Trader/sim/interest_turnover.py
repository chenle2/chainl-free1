from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from sim.position_overlay import distribute
from sim.position_signals import standardized


@dataclass(frozen=True)
class TurnoverPolicy:
    history_hours: int
    required_symbols: int
    limit: float
    winsor: float
    strength: float


@dataclass(frozen=True)
class TurnoverDecision:
    targets: np.ndarray
    scores: np.ndarray
    active: np.ndarray


def turnover_score(times, volume, log_interest, decision, policy):
    if (
        type(policy.history_hours) is not int
        or policy.history_hours < 1
        or type(policy.required_symbols) is not int
        or policy.required_symbols < 2
    ):
        raise ValueError("持仓量窗口与最低合约数必须有效")
    if not 0.0 < policy.limit <= 0.25 or not 0.0 < policy.winsor <= 3 or not 0.0 <= policy.strength <= 2.0:
        raise ValueError("权重参数无效")
    expected = np.arange(decision - 3600 * (policy.history_hours + 1), decision - 3600, 3600)
    if decision % 3600 or not np.array_equal(expected, times):
        raise ValueError("成交量窗口与行情截止时间不一致")
    if volume.ndim != 2 or len(volume) != len(times) or log_interest.shape != (volume.shape[1],):
        raise ValueError("合约数量和时间维度不一致")
    if (volume < 0.0).any() or np.isinf(volume).any() or np.isinf(log_interest).any():
        raise ValueError("合约成交量或未平仓量无效")
    quantity = volume.sum(axis=0)
    valid = np.isfinite(quantity) & (quantity > 0.0) & np.isfinite(log_interest)
    if valid.sum() < policy.required_symbols:
        valid[:] = False
    signed = np.log(np.where(valid, quantity, 1.0)) - log_interest
    z = standardized(np.where(valid, signed, np.nan)[None, :])[0]
    return np.clip(z, -policy.winsor, policy.winsor), valid


def tilt_shorts(targets, times, volume, log_interest, decision, policy):
    score, active = turnover_score(times, volume, log_interest, decision, policy)
    if targets.shape != score.shape or not targets.size or not np.isfinite(targets).all():
        raise ValueError("持仓目标与成交量未对齐")
    if abs(targets).sum() > 1.0 + 1.0e-8 or abs(targets).max() > policy.limit + 1.0e-8:
        raise ValueError("初始持仓超过预算或单合约限制")
    tradable = (targets < 0.0) & active
    if tradable.sum() <= 1 or policy.strength == 0.0:
        return TurnoverDecision(targets.copy(), score, active)
    amount = -targets[tradable]
    proportions = amount * np.exp(policy.strength * score[tradable])
    sized = distribute(proportions[None, :], np.array([[amount.sum()]]), policy.limit)[0]
    result = targets.astype(np.float64, copy=True)
    result[tradable] = -sized
    if (
        abs(amount.sum() - sized.sum()) > 1.0e-9
        or (result * targets < 0).any()
        or abs(result).max() > policy.limit + 1.0e-8
    ):
        raise ValueError("调权后空头方向或同侧预算发生变化")
    return TurnoverDecision(result, score, active)
