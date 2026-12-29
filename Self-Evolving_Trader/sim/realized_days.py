from __future__ import annotations

import numpy as np
from numba import njit

from .feedback import require


@njit(cache=True)
def cash_history(clock, market, marks, events, initial, fee, slip, leverage):
    result = np.zeros((len(clock), 10))
    result[:, 6] = np.inf
    qty = np.zeros(market.shape[1])
    basis = np.zeros_like(qty)
    debit = np.zeros_like(qty)
    seen = 0
    cash = initial
    for h in range(len(clock)):
        opening = cash
        for j in range(len(qty)):
            if not qty[j]:
                continue
            payment = qty[j] * market[h, j, 2]
            cash -= payment
            result[h, 3] += payment
            debit[j] += payment
        for minute in range(60):
            time = clock[h] + minute * 60
            for j in range(len(qty)):
                if not qty[j]:
                    continue
                worst = marks[h, minute, j, 2 if qty[j] > 0 else 1]
                if not 0 < worst < np.inf:
                    result[h, 7] += 1
                    continue
                value = abs(qty[j]) * worst
                margin = abs(qty[j]) * basis[j] / leverage
                cost = value * (fee + slip) + abs(qty[j]) * max(0.0002 * worst, market[h, j, 4] * 0.5)
                cover = margin + qty[j] * (worst - basis[j]) - cost - max(0.0, debit[j])
                result[h, 6] = min(result[h, 6], cover / value)
            while seen < len(events) and events[seen, 0] == time:
                row = events[seen]
                j = int(row[1])
                charge = row[5]
                if row[2] == 0:
                    assert abs(qty[j]) < 1e-7
                    gross = 0.0
                    qty[j] = row[3]
                    basis[j] = row[4]
                    debit[j] = charge
                    result[h, 4] += 1
                    worst = marks[h, minute, j, 2 if qty[j] > 0 else 1]
                    if 0 < worst < np.inf:
                        value = abs(qty[j]) * worst
                        cost = value * (fee + slip) + abs(qty[j]) * max(0.0002 * worst, market[h, j, 4] * 0.5)
                        cover = (
                            abs(qty[j]) * basis[j] / leverage + qty[j] * (worst - basis[j]) - cost - charge
                        )
                        result[h, 6] = min(result[h, 6], cover / value)
                    else:
                        result[h, 7] += 1
                else:
                    assert abs(qty[j] - row[14]) < 1e-7 and qty[j] * row[3] < 0
                    gross = -row[3] * (row[4] - basis[j])
                    debit[j] *= abs((qty[j] + row[3]) / qty[j])
                    qty[j] += row[3]
                    if abs(qty[j]) < 1e-8:
                        qty[j] = 0.0
                        debit[j] = 0.0
                    result[h, 5] += 1
                cash += gross - charge
                result[h, 1] += gross
                result[h, 2] += charge
                assert abs(gross - charge - row[8]) < 1e-6 and abs(cash - row[11]) < 1e-6
                seen += 1
        result[h, 0] = cash - opening
        result[h, 8] = np.count_nonzero(qty)
        result[h, 9] = cash
    assert seen == len(events) and np.count_nonzero(qty) == 0
    return result


def calendar_days(clock, ledger, net, timezone_hours):
    require(len(clock) == len(ledger) == len(net) and np.all(np.diff(clock) == 3600), "小时账本未连续")
    require((clock % 3600 == 0).all() and ledger.shape[1] == 10, "小时账本格式错误")
    np.testing.assert_allclose(ledger[:, 0], ledger[:, 1] - ledger[:, 2] - ledger[:, 3], atol=1e-7, rtol=0)
    np.testing.assert_allclose(np.diff(ledger[:, 9]), ledger[1:, 0], atol=1e-6, rtol=0)
    shift = timezone_hours * 3600
    a = (-int(clock[0] + shift) // 3600) % 24
    end = a + (len(clock) - a) // 24 * 24
    require(end > a, "没有完整自然日")
    values = ledger[a:end].reshape(-1, 24, 10)
    require(np.isfinite(values[:, :, :6]).all() and np.isfinite(values[:, :, 9]).all(), "现金账本有缺口")
    midnight = clock[a:end:24]
    require(((midnight + shift) % 86400 == 0).all(), "日界没有对齐")
    sums = values[:, :, :6].sum(1)
    equity = net[a:end].reshape(-1, 24).sum(1)
    cash = values[:, -1, 9]
    margin = values[:, :, 6].min(1)
    missing = values[:, :, 7].sum(1)
    active = values[:, -1, 8]
    return midnight, np.column_stack([sums, equity, cash, margin, missing, active])


def streak(mask):
    points = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8))).reshape(-1, 2)
    if not len(points):
        return 0, -1
    lengths = points[:, 1] - points[:, 0]
    peak = int(np.argmax(lengths))
    return int(lengths[peak]), int(points[peak, 0])


def score(midnight, rows, target, length, stress, timezone_hours):
    require(
        length > 0 and len(midnight) >= length and len(rows) == len(midnight) and target > 0, "目标窗口不完整"
    )
    require(
        np.all(np.diff(midnight) == 86400) and ((midnight + timezone_hours * 3600) % 86400 == 0).all(),
        "自然日缺失",
    )
    settled = rows[:, 0]
    require(np.isfinite(settled).all(), "已实现收益无效")
    eligible = (rows[:, 8] > stress) & (rows[:, 9] == 0) & (rows[:, 7] > 0)
    met = eligible & (settled >= target)
    longest, index = streak(met)
    win = np.lib.stride_tricks.sliding_window_view
    passes = win(met, length).all(1)
    valid = win(eligible, length).all(1)
    minimum = win(settled, length).min(1)
    floors = np.where(valid, minimum, -np.inf)
    ix = int(np.argmax(floors)) if valid.any() else -1
    totals = win(settled, length).sum(1)
    short = win(np.maximum(0, target - settled), length).sum(1)
    monthly = ((midnight + timezone_hours * 3600) // 86400).astype("datetime64[D]").astype("datetime64[M]")
    months, first, count = np.unique(monthly, return_index=True, return_counts=True)
    days = np.diff(np.r_[months, months[-1] + np.timedelta64(1, "M")].astype("datetime64[D]")).astype(int)
    whole = count == days
    closed = np.logical_and.reduceat(met, first) & whole
    return {
        "days": len(settled),
        "wins": int(met.sum()),
        "positive": int((settled > 0).sum()),
        "best": float(settled.max()),
        "worst": float(settled.min()),
        "verified": int(eligible.sum()),
        "longest": longest,
        "since": int(midnight[index]) if index >= 0 else None,
        "windows": int(passes.sum()),
        "months": int(closed.sum()),
        "fullMonths": int(whole.sum()),
        "bestFloor": float(floors[ix]) if ix >= 0 else None,
        "floorStart": int(midnight[ix]) if ix >= 0 else None,
        "mostDays": int(win(met, length).sum(1).max()),
        "bestSum": float(totals[valid].max()) if valid.any() else None,
        "deficit": float(short[valid].min()) if valid.any() else None,
        "unpriced": int((rows[:, 9] > 0).sum()),
        "marginDays": int((rows[:, 8] <= stress).sum()),
        "flatEnds": int((rows[:, 10] == 0).sum()),
    }
