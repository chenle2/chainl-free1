from __future__ import annotations
import numpy as np
from numba import njit

PARTS = "市场方向 同侧选币 仓位分配 模拟成交时点 滑点 手续费 到期处理 资金费 预计平仓成本变化".split()
HOLDING = "初始时间戳 退出时间戳 合约序号 平仓前方向 数量 入场均价 退出参考价 毛利 建仓执行支出 平仓执行支出 持仓资金费 净收益 执行支出后转亏 退出类型".split()
HOUR = (
    "时间戳 净收益".split()
    + PARTS
    + "最大负项 毛盈利转亏 最大亏损合约序号 该合约贡献 该合约原方向 该合约新方向 账面总持仓 账面净持仓".split()
)
PERIOD = "起始时间戳 终止时间戳 起始小时索引 终止小时索引 净收益".split() + PARTS + ["最大负项", "毛盈利转亏"]


@njit(cache=True)
def realized(clock, frame, detail):
    rows = frame.shape[0]
    log = np.empty(((rows + 1) * 20, 14))
    count = 0
    for j in range(20):
        entry = 0.0
        avg = 0.0
        paid = 0.0
        carry = 0.0
        held = 0.0
        for i in range(rows + 1):
            if i == rows:
                close = frame[i - 1, j, 1]
                q = 0.0
                costs = detail[i - 1, j, 4]
                ts = clock[i - 1] + 3599
            else:
                close = frame[i, j, 0]
                q = detail[i, j, 1]
                costs = detail[i, j, 2]
                carry += detail[i, j, 3]
                ts = clock[i]
            delta = q - held
            if abs(delta) < 1.0e-12:
                continue
            if held * delta >= 0.0:
                if held == 0.0:
                    entry = ts
                avg = (avg * abs(held) + close * abs(delta)) / abs(q)
                paid += costs
                held = q
                continue
            taken = min(abs(held), abs(delta))
            direction = 1.0 if held > 0 else -1.0
            frac = taken / abs(held)
            prior = paid * frac
            debit = costs * taken / abs(delta)
            funding = carry * frac
            gross = taken * direction * (close - avg)
            net = gross - prior - debit - funding
            log[count, 0] = entry
            log[count, 1] = ts
            log[count, 2] = j
            log[count, 3] = direction
            log[count, 4] = taken
            log[count, 5] = avg
            log[count, 6] = close
            log[count, 7] = gross
            log[count, 8] = prior
            log[count, 9] = debit
            log[count, 10] = funding
            log[count, 11] = net
            log[count, 12] = int(gross >= 0 and net < 0)
            log[count, 13] = 3 if i == rows else 2 if q * held < 0.0 else 1 if q == 0.0 else 0
            count += 1
            if q * held <= 0.0:
                avg = close
                entry = ts
                carry = 0.0
                paid = costs - debit
            else:
                paid -= prior
                carry -= funding
            held = q
    return log[:count].copy()


def equal(values, ret, valid):
    market = values.sum(1) * (ret * valid).sum(1) / np.maximum(valid.sum(1), 1)
    benchmark = np.zeros_like(market)
    for sign in (1.0, -1.0):
        side = sign * values > 0
        benchmark += (values * side).sum(1) * (ret * side).sum(1) / np.maximum(1, side.sum(1))
    return np.column_stack((market, benchmark - market, (values * ret).sum(1) - benchmark))


def fill_cost(delta, price, liquidity, expense, valid, slippage, commission):
    active = valid & (delta != 0.0)
    x = delta[active]
    px = price[active]
    paid = expense[active]
    slip = slippage * (1.0 + np.sqrt(abs(x) * px / np.maximum(1.0, 0.001 * liquidity[active]))) / 1.0e4
    actual = (paid + x * px) / (x + abs(x) * (commission / 1.0e4))
    executed = actual / (1.0 + np.sign(x) * slip)
    assert (actual > 0).all() and (executed > 0).all()
    breakdown = np.zeros((*delta.shape, 4))
    breakdown[active] = np.column_stack(
        (
            x * (executed - px),
            x * (actual - executed),
            abs(x) * actual * (commission / 1.0e4),
            np.zeros(len(px)),
        )
    )
    breakdown[~active, 3] = expense[~active]
    np.testing.assert_allclose(breakdown.sum(2), expense, atol=1.0e-6, rtol=0.0)
    return -breakdown.sum(1)


def attribution(clock, frame, detail, slippage, commission):
    op, close, _, volume, _, live, previous = np.moveaxis(frame, 2, 0)
    _, qty, fee, funding, reserve, net, _ = np.moveaxis(detail, 2, 0)
    held = np.vstack([np.zeros((1, 20)), qty[:-1]])
    change = equal(held * previous, (op - previous) / previous, live > 0)
    change += equal(qty * op, (close - op) / op, live > 0)
    cost = fill_cost(qty - held, op, volume, fee, live > 0, slippage, commission)
    cost[-1:] += fill_cost(
        -qty[-1:], close[-1:], volume[-1:], reserve[-1:], np.ones((1, 20), dtype=bool), slippage, commission
    )
    old = reserve.sum(1)
    old[-1] = 0.0
    provision = np.r_[0.0, old[:-1]] - old
    parts = np.column_stack((change, cost, -funding.sum(1), provision))
    value = net.sum(1)
    assert parts.shape == (len(clock), len(PARTS))
    np.testing.assert_allclose(parts.sum(1), value, atol=1.0e-6, rtol=0.0)
    culprit = net.argmin(1)
    rows = np.arange(len(value))
    failed = value < 0
    negative = np.where(failed, parts.argmin(1), -1)
    sunk = failed & (change.sum(1) >= 0.0)
    gross = np.abs(qty * close).sum(1)
    exposure = (qty * close).sum(1)
    hours = np.column_stack(
        (
            clock,
            value,
            parts,
            negative,
            sunk,
            culprit,
            net[rows, culprit],
            np.sign(held[rows, culprit]),
            np.sign(qty[rows, culprit]),
            gross,
            exposure,
        )
    )
    positions = realized(np.asarray(clock), np.asarray(frame), detail)
    assert len(HOUR) == hours.shape[1] and len(HOLDING) == positions.shape[1]
    np.testing.assert_allclose(positions[:, 11].sum(), value.sum(), rtol=0.0, atol=1.0e-5)
    return hours, positions


def windows(hourly, starts, ends):
    prefix = np.vstack((np.zeros((1, len(PARTS) + 1)), hourly[:, 1 : 2 + len(PARTS)].cumsum(0)))
    records = prefix[ends] - prefix[starts]
    loss = records[:, 0] < 0.0
    neg = np.where(loss, records[:, 1:].argmin(1), -1)
    cash = loss & (records[:, 1:4].sum(1) >= 0.0)
    result = np.column_stack(
        [hourly[starts, 0], hourly[ends - 1, 0] + 3600, starts, ends, records, neg, cash]
    )
    assert result.shape[1] == len(PERIOD) and np.isclose(
        result[:, 4].sum(), hourly[:, 1].sum(), atol=1.0e-5, rtol=0
    )
    return result


def review(data, detail, phase, spacing, costs):
    hours = []
    trades = []
    starts = []
    for a, b in data.spans:
        period, closed = attribution(data.clock[a:b], data.hour[a:b], detail[a:b], costs[0], costs[1])
        hours.append(period)
        trades.append(closed)
        starts.extend(range(a + phase, b, spacing))
        starts.append(a)
    frame = np.vstack(hours)
    records = np.vstack(trades)
    begin = np.unique(np.asarray(starts))
    day = np.arange(0, len(frame), 24)
    result = dict(
        hourly=frame,
        exits=records,
        cycles=windows(frame, begin, np.r_[begin[1:], len(frame)]),
        daily=windows(frame, day, day + 24),
    )
    assert abs(frame[:, 1].sum() - records[:, 11].sum()) < 1e-5
    return result
