from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TransferEvidence:
    active: np.ndarray
    valid: np.ndarray
    shift: np.ndarray
    contrasts: np.ndarray
    triggers: np.ndarray
    opposing: np.ndarray


def relative_strength(clock, bars, price, volume, bought, levels, window, interest_hours):
    if clock.ndim != 1 or not len(clock) or np.any(clock % 3600) or not np.all(np.diff(clock) == 3600):
        raise ValueError("决策时刻不连续")
    if any(type(k) is not int or k <= 0 for k in (window, interest_hours)):
        raise ValueError("窗口无效")
    full = np.arange(clock[0] - 3600 * (max(window, interest_hours) + 2), clock[-1] - 3600, 3600)
    if not np.array_equal(full, bars):
        raise ValueError("成交和持仓档案未与截止时间对齐")
    size = price.shape
    if (
        price.ndim != 2
        or size[0] != len(full)
        or volume.shape != size
        or bought.shape != size
        or levels.shape != (*size, 3)
    ):
        raise ValueError("市场数据维度不一致")
    if (
        np.any(volume < 0.0)
        or np.any(bought < 0.0)
        or np.any(bought > volume + 1.0e-6)
        or np.any(price <= 0.0)
    ):
        raise ValueError("市场价格或主动量无效")
    idx = len(full) - len(clock) + np.arange(len(clock))

    def roll(x):
        sums = np.cumsum(np.where(np.isfinite(x), x, 0.0), axis=0)
        counts = np.cumsum(np.isfinite(x), axis=0)
        ready = counts[idx] - counts[idx - window] == window
        return np.where(ready, sums[idx] - sums[idx - window], np.nan)

    turnover = roll(volume)
    buy = roll(bought)
    flow = np.divide(2.0 * buy - turnover, turnover, out=np.full_like(buy, np.nan), where=turnover > 0.0)
    return (
        np.stack(
            (
                price[idx] / price[idx - window] - 1.0,
                flow,
                np.expm1(levels[idx, :, 0] - levels[idx - interest_hours, :, 0]),
                np.expm1(levels[idx, :, 1] - levels[idx, :, 2]),
            ),
            axis=2,
        )
        * 100.0
    )


def evaluate_transfer(original, adjusted, observations, tolerance):
    if original.ndim != 2 or original.shape != adjusted.shape or observations.shape != (*original.shape, 4):
        raise ValueError("调仓目标和观察记录未对齐")
    if not np.isfinite(original).all() or not np.isfinite(adjusted).all() or not 0.0 < tolerance < 1.0e-4:
        raise ValueError("权重或精度无效")
    diff = adjusted - original
    added = np.maximum(-diff, 0.0)
    reduced = np.maximum(diff, 0.0)
    weights = added.sum(1)
    if np.any(abs(added.sum(1) - reduced.sum(1)) > tolerance):
        raise ValueError("调权前后账户的净目标发生改变")
    active = weights > tolerance
    missing = np.any((abs(diff) > tolerance) & ~np.isfinite(observations).all(2), axis=1)
    usable = active & ~missing
    normalized = np.where(np.isfinite(observations), observations, 0.0)
    up = (normalized * added[:, :, None]).sum(1) / np.maximum(weights[:, None], tolerance)
    down = (normalized * reduced[:, :, None]).sum(1) / np.maximum(reduced.sum(1, keepdims=True), tolerance)
    delta = np.where(usable[:, None], up - down, 0.0)
    flags = delta > 1.0e-9
    return TransferEvidence(active, usable, weights, delta, flags, flags.sum(1))


def target(base, small, large, records, option):
    against = records.opposing
    if option == 0:
        return large.copy()
    if option == 1:
        return base.copy()
    if option == 2:
        return small.copy()
    if option in (3, 4):
        count = against if option == 3 else 4 - against
        proposed = np.where((count >= 3)[:, None], base, np.where((count == 2)[:, None], small, large))
    elif option == 5:
        proposed = np.where((against == 4)[:, None], base, large)
    elif option == 6:
        proposed = np.where((against >= 3)[:, None], small, large)
    elif 7 <= option <= 10:
        proposed = np.where(records.triggers[:, option - 7, None], base, large)
    else:
        raise ValueError("没有对应的调仓策略")
    return np.where(records.valid[:, None], proposed, large)
