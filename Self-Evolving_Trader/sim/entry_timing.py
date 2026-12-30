from __future__ import annotations

import numpy as np
from numba import njit

from .feedback import require
from .opposing_pressure import conflict, decision_values

NAMES = (
    "方向",
    "当前数量",
    "连续时长",
    "反向增仓",
    "曾反向增仓",
    "预警后时长",
    "前一小时方向变动",
    "一小时主动",
    "前十二分主动",
    "前十二分变动",
    "六小时方向变动",
    "一小时市场变动",
    "一小时相对变动",
    "历史持仓量变化",
    "大户持仓方向",
    "账户分歧",
    "增仓占比",
    "增仓时主动",
    "持仓量周转",
    "短期成交额",
    "短期对侧金额",
    "近期振幅",
    "标记价偏离",
    "距日终",
    "钟点正弦",
    "钟点余弦",
)
SUMMARY = (
    "状态",
    "失败时间",
    "首小时笔数",
    "首小时金额",
    "开仓笔数",
    "平仓笔数",
    "毛额",
    "手续费",
    "资金费",
    "结算净额",
    "最大回撤",
    "最低权益增量",
    "日损触发天",
    "首日到账",
    "首日净值变化",
    "隔夜名义金额",
    "双达标天数",
    "保护成交",
    "最小逐仓余量",
)


@njit(cache=True)
def signal_memory(raw, features, ranges, price, flow):
    result = np.full((len(raw), 2, 4), np.nan)
    for a, b in ranges:
        for i in range(a, b):
            for k in range(2):
                v = raw[i, k]
                if not v:
                    continue
                j = abs(v) - 1
                side = 1 if v > 0 else -1
                prior = -1
                if i > a:
                    prior = 0 if raw[i - 1, 0] == v else 1 if raw[i - 1, 1] == v else -1
                old = result[i - 1, prior, 0] if prior >= 0 else 0.0
                lag = result[i - 1, prior, 3] if prior >= 0 else -1.0
                warning = conflict(
                    side * features[i, j, 0], side * features[i, j, 1], features[i, j, 2], price, flow, 1
                )
                since = 0.0 if warning else lag + 1 if lag >= 0 else -1.0
                result[i, k, 0] = old + 1
                result[i, k, 1] = 1.0 if warning else 0.0
                result[i, k, 2] = 1.0 if since >= 0.0 else 0.0
                result[i, k, 3] = since
    return result


def positive_log(x):
    return np.log(np.where((x > 0) & np.isfinite(x), x, np.nan))


def input_table(clock, raw, tape, marks, positions, ranges, spec):
    minute = spec["固定"]
    require(
        raw.shape == (len(clock), 2)
        and len(clock) == len(tape)
        and marks.shape[:3] == tape.shape[:3]
        and positions.shape[:2] == (len(clock), tape.shape[2]),
        "逐小时状态宽度不符",
    )
    require(
        np.all(np.diff(clock) == 3600) and np.max(np.abs(raw), initial=0) <= tape.shape[2],
        "决策编号或时序有误",
    )
    values = decision_values(tape, positions[:, :, 1], ranges, minute)
    memory = signal_memory(raw, values, ranges, spec["告警变动"], spec["告警成交"])
    volume = tape[:, :minute, :, 3:5].sum(1, dtype=float)
    total = volume.sum(2)
    flow = np.divide(
        volume[:, :, 1] - volume[:, :, 0],
        total,
        out=np.full_like(total, np.nan),
        where=(total > 0) & np.isfinite(total),
    )
    end = positive_log(tape[:, minute - 1, :, 0])
    move = np.full_like(end, np.nan)
    long = np.full_like(end, np.nan)
    for a, b in ranges:
        move[a + 1 : b] = end[a + 1 : b] - positive_log(tape[a : b - 1, -1, :, 0])
        if b - a > 6:
            long[a + 6 : b] = end[a + 6 : b] - end[a : b - 6]
    market = np.ma.median(np.ma.masked_invalid(values[:, :, 0]), axis=1).filled(np.nan)
    market[np.isfinite(values[:, :, 0]).sum(1) < 12] = np.nan
    high = positive_log(marks[:, :minute, :, 1].max(1))
    low = positive_log(marks[:, :minute, :, 2].min(1))
    spread = end - positive_log(marks[:, minute - 1, :, 3])
    local = (clock + spec["偏移"]) // 3600 % 24
    activity = (raw != 0).sum(1)
    slots = np.full((len(clock), 2, len(NAMES)), np.nan)
    rows, k = np.nonzero(raw)
    ids = abs(raw[rows, k]) - 1
    side = np.sign(raw[rows, k])
    h = local[rows]
    subset = positions[rows, ids]
    turnover = volume[rows, ids, (side > 0).astype(int)]
    slots[rows, k] = np.column_stack(
        [
            side,
            activity[rows],
            memory[rows, k],
            side * values[rows, ids, 0],
            side * values[rows, ids, 1],
            side * flow[rows, ids],
            side * move[rows, ids],
            side * long[rows, ids],
            market[rows],
            side * (values[rows, ids, 0] - market[rows]),
            subset[:, 1],
            side * subset[:, 2],
            side * subset[:, 3],
            subset[:, 8],
            side * subset[:, 9],
            subset[:, 0],
            positive_log(total[rows, ids]),
            positive_log(turnover),
            high[rows, ids] - low[rows, ids],
            side * spread[rows, ids],
            24 - h,
            np.sin(2 * np.pi * h / 24),
            np.cos(2 * np.pi * h / 24),
        ]
    )
    valid = np.isfinite(slots)
    counts = valid.sum(1)
    available = (counts == activity[:, None]) & (counts > 0)
    return np.divide(
        np.where(valid, slots, 0).sum(1), counts, out=np.full_like(slots[:, 0], np.nan), where=available
    )


def summarize(ledger, state, log, stamp, code, when, target):
    row = np.full(len(SUMMARY), np.nan)
    row[:2] = code, when
    if code:
        return row
    require(
        len(ledger) == 2
        and not ledger[-1, 20]
        and abs(state[0] - ledger[-1, 1]) < 1e-6
        and abs(state[0] - ledger[0, 0] - ledger[:, 13].sum()) < 1e-6
        and abs(ledger[:, 19].sum() - ledger[:, 13].sum()) < 1e-6,
        "逐日结算现金和净值未核平",
    )
    require(
        abs(ledger[:, 2].sum() - ledger[:, 3].sum() - ledger[:, 4].sum() - ledger[:, 13].sum()) < 1e-6,
        "资金费或成交成本不符",
    )
    first = log[(log[:, 0] >= stamp) & (log[:, 0] < stamp + 3600) & (log[:, 6] == 0)]
    require(
        len(first) <= 2 and int(state[7]) == int(ledger[:, 5].sum() + ledger[:, 6].sum()),
        "首小时或全程交易笔数不符",
    )
    row[2:] = [
        len(first),
        abs(first[:, 2] * first[:, 3]).sum(),
        ledger[:, 5].sum(),
        ledger[:, 6].sum(),
        ledger[:, 2].sum(),
        ledger[:, 3].sum(),
        ledger[:, 4].sum(),
        ledger[:, 13].sum(),
        state[4],
        ledger[:, 19].min(),
        (ledger[:, 12] < 0).sum(),
        ledger[0, 13],
        ledger[0, 19],
        ledger[0, 20],
        ((ledger[:, 13] >= target) & (ledger[:, 19] >= target)).sum(),
        ledger[:, 8].sum(),
        ledger[:, 11].min(),
    ]
    return row
