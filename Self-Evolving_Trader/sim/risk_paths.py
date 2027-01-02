from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .conditional_fills import run_session
from .feedback import require
from .overnight_cash import reconcile
from .realized_days import streak

HEAD = [
    "状态",
    "失败时刻",
    "天数",
    "结清",
    "已结余额",
    "净额",
    "每小时",
    "最大回撤",
    "最差净值日",
    "最差百分之五",
    "最深日损",
    "最大超日损",
    "最低余量",
    "低点余额",
    "入场",
    "平仓",
    "手续费",
    "资金费",
    "空仓日",
    "双达标",
    "连续",
    "完整三十日",
    "最高日",
    "日损天",
    "保护笔数",
    "净值变化",
]


@dataclass(frozen=True)
class Route:
    orders: np.ndarray
    permitted: np.ndarray
    calendar: np.ndarray
    active: np.ndarray


@njit(cache=True)
def expand_intents(intents, horizon, ends, width):
    n = len(intents)
    orders = np.zeros((n, 2), np.int64)
    permitted = np.zeros((n, width))
    gate = 0
    b = 0
    for i in range(n):
        if i >= ends[b]:
            b += 1
        if intents[i] == 0:
            continue
        assert i >= gate and 1 <= abs(intents[i]) <= width
        until = min(i + horizon[i], ends[b], i + 24 - i % 24)
        orders[i:until, 0] = intents[i]
        permitted[i, abs(intents[i]) - 1] = 1.0
        gate = min(i + horizon[i] + 1, i + 24 - i % 24)
    return orders, permitted


def calendar(n, cfg):
    return np.tile(np.array([2, 0, 0, 0, cfg[2], cfg[3], cfg[5], cfg[7]]), (n, 1))


def extend_route(base, orders, allowed, kind):
    n = len(base.active)
    require(
        len(orders) == len(allowed) == n * 24
        and orders.shape == base.orders.shape
        and allowed.shape == base.permitted.shape
        and kind in (0, 1, 2),
        "持仓日历错误",
    )
    if not kind:
        return base
    policy = base.calendar.copy()
    enabled = np.ones(n, bool)
    if kind == 1:
        policy[:, 0] = 0
        return Route(orders, allowed, policy, enabled)
    extra = ~base.active
    policy[extra, 0] = 0
    policy[:-1, 0][extra[1:]] = 0
    mask = extra.repeat(24)[:, None]
    return Route(
        np.where(mask, orders, base.orders), np.where(mask, allowed, base.permitted), policy, enabled
    )


def candidate_windows(route, days):
    n = len(route.active)
    require(days > 0 and days <= n and route.orders.shape == (n * 24, 2), "日历窗口不匹配")
    any_order = (route.orders != 0).reshape(n, -1).any(1)
    possible = any_order.copy()
    possible[1:] |= any_order[:-1] & (route.calendar[:-1, 0] != 0)
    windows = np.lib.stride_tricks.sliding_window_view(possible, days)
    return np.flatnonzero(windows.all(1) & any_order[: n - days + 1])


def replay(route, source, config, start, end, log):
    n = end - start
    require(0 <= start < end <= len(route.active), "资金回放范围错误")
    state = np.array([config[0], config[0], 0.0, config[0], 0.0, config[0], config[0], 0.0])
    days = np.zeros((n, 28))
    days[:, 11] = np.inf
    fills = np.zeros((n * 144 if log else 0, 16))
    decisions = np.zeros((n, 2), np.int64)
    origin = (source[0][0][0] + start * 86400 + int(config[14])) // 86400
    total = 0
    for segment in source:
        length = len(segment[0])
        first = max(start * 24 - total, 0)
        last = min(end * 24 - total, length)
        if first < last:
            i = slice(total, total + length)
            code, h, m = run_session(
                *segment,
                route.orders[i],
                route.permitted[i],
                config,
                first,
                last,
                state,
                origin,
                days,
                route.active[start:end],
                route.calendar[start:end],
                fills,
                decisions,
            )
            if code:
                return code, int(segment[0][h] + m * 60), days, state, fills[fills[:, 0] > 0]
        total += length
        if total >= end * 24:
            break
    require(
        total >= end * 24 and np.all(days[:, 1] > 0) and abs(state[0] - config[0] - days[:, 13].sum()) < 1e-6,
        "全程未结清",
    )
    trades = fills[: int(state[7])]
    if log:
        require(
            len(trades) == int(days[:, 5:7].sum())
            and abs(trades[:, 4].sum() - days[:, 3].sum()) < 1e-6
            and abs(trades[:, 5].sum() - days[:, 2].sum()) < 1e-6,
            "逐笔金额或费用差异",
        )
    return 0, -1, days, state, trades


def summary(code, stamp, ledger, state, policy, config, goal):
    settled = ledger[:, 1] > 0
    require(not ((~settled[:-1]) & settled[1:]).any(), "账户中途跳过交易日")
    n = int(settled.sum())
    days = ledger[settled]
    if not n:
        return [code, stamp, len(ledger), 0, config[0]] + [None] * (len(HEAD) - 5)
    pnl = days[:, 19]
    cash = days[:, 13]
    require(
        abs(cash.sum() - days[-1, 1] + config[0]) < 1e-6
        and abs(days[:, 2].sum() - days[:, 3].sum() - days[:, 4].sum() - cash.sum()) < 1e-6,
        "现金与交易损益不符",
    )
    hits = (pnl >= goal) & (cash >= goal)
    count = int(hits.sum())
    link = streak(hits)[0]
    if not code:
        cross = reconcile(days[:, :23], config[0], goal, True)
        require(count == cross[0] and link == cross[1], "目标对照错误")
    present = days[:, 11][np.isfinite(days[:, 11])]
    cap = np.minimum(days[:, 0], config[0]) + policy[:n, 5] * np.maximum(days[:, 0] - config[0], 0.0)
    limit = cap * policy[:n, 7]
    net = None if code else float(cash.sum())
    tail = int(np.ceil(len(days) * 0.05))
    return [
        code,
        stamp,
        len(ledger),
        n,
        days[-1, 1],
        net,
        None if code else net / (24 * len(days)),
        None if code else 100 * state[4],
        pnl.min(),
        np.sort(pnl)[:tail].mean(),
        days[:, 9].max(),
        max(0.0, (days[:, 9] - limit).max()),
        min(present) if len(present) else None,
        days[:, 1].min(),
        int(days[:, 5].sum()),
        int(days[:, 6].sum()),
        days[:, 3].sum(),
        days[:, 4].sum(),
        int(((days[:, 5] == 0) & (days[:, 21] == 0)).sum()),
        count,
        int(link),
        int(not code and link >= 30),
        pnl.max(),
        int((days[:, 12] < 0).sum()),
        int(days[:, 8].sum()),
        float(pnl.sum()),
    ]
