from __future__ import annotations

import numpy as np

from .feedback import require


def shifted_effects(net, pauses):
    require(net.ndim == 1 and pauses.ndim == 2 and len(net) == len(pauses), "序列长度不一致")
    require(np.isfinite(net).all() and pauses.dtype == np.bool_, "待对照样本不明确")
    observed = np.fft.rfft(net)[:, None]
    policies = np.fft.rfft(pauses, axis=0)
    shifts = -np.fft.irfft(observed * np.conj(policies), n=len(net), axis=0)
    for lag in (0, 1, len(net) - 1):
        exact = -(net[:, None] * np.roll(pauses, lag, axis=0)).sum(0)
        require(np.allclose(exact, shifts[lag], atol=1e-8, rtol=0), "平移回放方向错误")
    np.testing.assert_allclose(shifts.mean(0), -net.sum() * pauses.mean(0), rtol=0, atol=1e-8)
    return shifts


def resample_blocks(x, span, draws, generator):
    require(x.ndim == 2 and span > 0 and len(x) > span and draws > 1 and np.isfinite(x).all(), "分块样本错误")
    n, width = x.shape
    count, tail = divmod(n, span)
    prefix = np.vstack([np.zeros((1, width)), np.cumsum(np.vstack([x, x[:span]]), axis=0)])
    complete = prefix[span : span + n] - prefix[:n]
    extra = prefix[tail : tail + n] - prefix[:n]
    estimates = np.empty((draws, width))
    for lo in range(0, draws, 96):
        hi = min(draws, lo + 96)
        starts = generator.integers(0, n, size=(hi - lo, count + int(tail > 0)))
        total = complete[starts[:, :count]].sum(1)
        if tail:
            total += extra[starts[:, -1]]
        estimates[lo:hi] = total / n
    return estimates


def simultaneous_bounds(x, estimates, level):
    require(
        0.5 < level < 1 and x.ndim == estimates.ndim == 2 and x.shape[1] == estimates.shape[1],
        "校正范围不一致",
    )
    observed = x.mean(0)
    error = estimates - observed
    se = error.std(0, ddof=1)
    usable = se > 1e-12
    single = np.full_like(se, np.nan)
    joint = single.copy()
    if not usable.any():
        return observed, se, single, joint, None
    maximum = (error[:, usable] / se[usable]).max(1)
    multiplier = float(np.quantile(maximum, level, method="higher"))
    single[usable] = observed[usable] - np.quantile(error[:, usable], level, axis=0, method="higher")
    joint[usable] = observed[usable] - se[usable] * multiplier
    require(np.all(joint[usable] <= single[usable] + 1e-10), "同时下界过高")
    return observed, se, single, joint, multiplier


def without_periods(days, values, offset):
    require(np.all(np.diff(days) == 86400) and len(days) == len(values), "核对日期不完整")
    months = ((days + offset) // 86400).astype("datetime64[D]").astype("datetime64[M]")
    years = months.astype("datetime64[Y]")
    grand = values.sum(0)
    result = []
    for labels in (months, years):
        periods, ids = np.unique(labels, return_inverse=True)
        totals = np.zeros((len(periods), values.shape[1]))
        np.add.at(totals, ids, values)
        np.testing.assert_allclose(totals.sum(0), grand, atol=1e-8, rtol=0)
        best = totals.argmax(axis=0)
        result.append((periods, totals, periods[best], grand - totals.max(0)))
    return result
