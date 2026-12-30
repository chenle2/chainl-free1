from __future__ import annotations

import numpy as np

from .feedback import require

FIELDS = (
    "状态",
    "配对日终",
    "可学习时间",
    "原组日终现金",
    "试验日终现金",
    "原组日终净值",
    "试验日终净值",
    "已结增量",
    "权益增量",
    "标准化权益增量",
    "原余仓",
    "试验余仓",
    "毛额差",
    "手续费差",
    "资金费差",
    "浮盈差",
    "开仓差",
    "保护平仓差",
)


def interval(ledger, index, horizons):
    require(
        0 <= index < len(ledger) and len(horizons) > 0 and min(horizons) > 0 and not ledger[0, 21],
        "复核区间有误",
    )
    starts = np.flatnonzero(ledger[: index + 1, 21] == 0)
    first = int(starts[-1])
    require(abs(ledger[first, 0] - ledger[first, 17]) < 1e-6, "非空仓日不能重新初始化")
    return first, min(index + max(horizons) + 1, len(ledger))


def pair_outcomes(full, changed, day, from_day, stop, flag, stamp, spec):
    base = spec["本金"]
    cash = full[day, 0]
    capacity = min(base, cash) + spec["复投"] * max(0, cash - base)
    require(capacity > 0 and from_day <= day < stop and len(changed) == stop - from_day, "账户还原范围变化")
    tolerance = spec["误差"]
    np.testing.assert_allclose(changed[: day - from_day, :], full[from_day:day, :], rtol=0, atol=tolerance)
    np.testing.assert_allclose(
        changed[day - from_day, [0, 17, 21]], full[day, [0, 17, 21]], rtol=0, atol=tolerance
    )
    rows = np.full((len(spec["结果日"]), len(FIELDS)), np.nan)
    for i, n in enumerate(spec["结果日"]):
        end = day + n - 1
        deadline = stamp + (day + n) * 86400
        rows[i, :3] = [4, deadline, deadline + spec["隔离"] * 86400]
        if end >= len(full):
            continue
        require(end + 1 < stop or stop == len(full), "误用人工平仓的终点")
        left = full[day : end + 1]
        right = changed[day - from_day : end - from_day + 1]
        if right[-1, 1] <= 0:
            require(flag > 0, "未结清的结果缺少失败记录")
            rows[i, 0] = flag
            continue
        a, b = left[-1], right[-1]
        net = b[1] - a[1]
        equity = b[18] - a[18]
        floating = (b[18] - b[1]) - (a[18] - a[1])
        d = right.sum(0, where=np.isfinite(right)) - left.sum(0, where=np.isfinite(left))
        require(
            abs(net - d[13]) < tolerance
            and abs(net - d[2] + d[3] + d[4]) < tolerance
            and abs(equity - d[19]) < tolerance
            and abs(net + floating - equity) < tolerance,
            "逐笔现金和净值增量未核平",
        )
        rows[i, 0] = 0
        rows[i, 3:] = [
            a[1],
            b[1],
            a[18],
            b[18],
            net,
            equity,
            equity * base / capacity,
            a[20],
            b[20],
            d[2],
            d[3],
            d[4],
            floating,
            d[5],
            d[8],
        ]
    return rows


def opening_events(trace, stamps, minute):
    rows = trace[trace[:, 6] == 0]
    tick = rows[:, 0].astype(np.int64)
    require((tick % 3600 == minute * 60).all(), "已成交时点偏离原有条件")
    hours, count = np.unique(tick - minute * 60, return_counts=True)
    ix = np.searchsorted(stamps, hours)
    require(
        np.all(ix < len(stamps)) and np.array_equal(stamps[ix], hours) and np.all(count <= 2),
        "成交时点找不到事前意向",
    )
    return ix, count
