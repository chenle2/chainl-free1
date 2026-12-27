from __future__ import annotations
import math
import numpy as np


def rebalance_targets(weights, previous, turnover, listed, scores, limit, method):
    if type(method) is not int or not 0 <= method <= 4:
        raise ValueError("未知调仓方式")
    if not 0 < limit < math.inf or weights.ndim != 1 or not weights.size:
        raise ValueError("资金或合约列表无效")
    if (
        any(x.shape != weights.shape for x in (previous, turnover, listed, scores))
        or listed.dtype != np.bool_
    ):
        raise ValueError("合约数量不一致")
    if any(not np.isfinite(x).all() for x in (weights, previous, turnover)) or np.any(turnover < 0):
        raise ValueError("成交额、仓位或权重缺失")
    if abs(np.sum(weights)) > 1.0e-9 or np.sum(abs(weights)) > 1.0000001 or abs(weights).max() > 0.2500001:
        raise ValueError("需要等额多空方案")
    cap = np.where(listed, np.minimum(0.0025 * turnover, limit * 0.25), 0.0)
    raw = weights * limit
    clipped = np.clip(raw, -cap, cap)
    gap = float(math.fsum(clipped))
    if method == 0 or abs(gap) < 1.0e-7:
        return weights.copy(), gap, gap
    side = math.copysign(1.0, gap)
    over = side * clipped > 0.0
    remaining = abs(gap)
    if method in (1, 2):
        sizes = abs(clipped[over])
        available = max(0.0, math.fsum(sizes) - remaining)
        fixed = (
            np.minimum(sizes, np.maximum(0.0, side * previous[over])) if method == 2 else np.zeros_like(sizes)
        )
        total = math.fsum(fixed)
        if total > available:
            matched = fixed * (available / total)
        else:
            extras = sizes - fixed
            matched = fixed + extras * min(1.0, (available - total) / max(1.0e-10, math.fsum(extras)))
        clipped[over] = side * matched
    else:
        reference = -side * scores if method == 3 else turnover
        choices = np.flatnonzero(listed & (weights == 0.0) & np.isfinite(reference) & (cap > 0))
        for j in choices[np.argsort(-reference[choices], kind="stable")]:
            addition = min(remaining, cap[j])
            clipped[j] = -side * addition
            remaining -= addition
            if remaining < 1.0e-8:
                break
    adjusted = clipped / limit
    final = math.fsum(clipped)
    if (
        abs(final) > abs(gap) + 1.0e-6
        or abs(adjusted).sum() > 1.0000001
        or (abs(clipped) > cap + 1.0e-7).any()
    ):
        raise ValueError("调整后超出成交能力或资金上限")
    return adjusted, gap, final
