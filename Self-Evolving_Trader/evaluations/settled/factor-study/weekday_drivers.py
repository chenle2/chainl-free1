from __future__ import annotations

from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import csv
import numpy as np

from schedule_profiles import rebalance
from weekday_check import FOLDER, FEES, sample_month, utc, timestamp, month_edges, SPAN, shift, write_csv

with (FOLDER / "selection.csv").open(encoding="utf-8-sig") as stream:
    SKIP = {(r[0], int(r[1])): int(r[3]) for r in list(csv.reader(stream))[1:]}


def friction(quantity, price, tick, level):
    size = abs(quantity) * price
    return size * (
        (5.0 + 1.0 + np.sqrt(size / np.maximum(1.0, level * 0.001))) / 1.0e4
        + 0.5 * np.maximum(tick / price, 4.0e-4)
    )


def plan(month, start, raw, mask):
    v = month.view
    p = v.panel
    n = len(p.time) - start
    target, scheduled = shift(raw, start, 1, 48, mask, None)
    cost = FEES[0]
    log = np.zeros((n, len(p.symbols) + 2))
    ticks = np.broadcast_to(p.ticks, p.open.shape)
    totals = rebalance(
        p.open,
        p.close,
        v.volume,
        p.funding,
        ticks,
        v.step,
        v.minimum,
        v.min_amount,
        v.live,
        target,
        start,
        scheduled,
        10000.0,
        10000.0,
        cost.spread,
        cost.slippage,
        cost.commission,
        1,
        0.005,
        0.0025,
        0.25,
        (0.0, False, 1, 1, 0.0),
        log,
    )
    held = log[:, 2:]
    previous = np.vstack([np.zeros_like(held[:1]), held[:-1]])
    trade = held - previous
    execution = p.open[start:]
    before = p.close[start - 1 : -1]
    after = p.close[start:]
    mark = held * after
    price = (execution - before) * previous + (after - execution) * held
    carry = p.funding[start:] * previous
    liquidity = v.volume[start - 2 : -2]
    fees = friction(trade, execution, ticks[start:], liquidity) + 0.002 * abs(trade) * execution * (
        ~v.live[start:]
    )
    reserve = friction(held, after, ticks[start:], liquidity)
    change = reserve - np.vstack([np.zeros_like(reserve[:1]), reserve[:-1]])
    net = price - carry - fees - change
    np.testing.assert_allclose(net.sum(1), totals[0], atol=1.0e-6, rtol=0.0)
    np.testing.assert_allclose(
        [carry.sum(), fees.sum() + reserve[-1].sum()], [totals[3], totals[2]], atol=1.0e-6
    )
    return totals[0], np.stack(
        [net, price, -carry, -fees - change, mark, previous * execution, held * execution], axis=2
    )


def period(bound):
    tag, mo, raw = sample_month(bound)
    p = mo.view.panel
    attribution = []
    cases = []
    all_symbols = []
    for index in range(48):
        first = mo.initial + index
        clock = p.time[first:]
        chosen = SKIP[tag, index]
        dates = clock[::48]
        days = (dates // 86400 + 3) % 7
        mask = days == chosen
        baseline, prior = plan(mo, first, raw, np.zeros_like(mask))
        new, active = plan(mo, first, raw, mask)
        revised = active - prior
        increments = new - baseline
        control_total = 10000.0 + np.r_[0.0, np.cumsum(baseline)]
        path = 10000.0 + np.r_[0.0, np.cumsum(new)]
        dd = 1.0 - path / np.maximum.accumulate(path)
        trough = int(np.argmax(dd))
        peak = int(np.argmax(path[: trough + 1]))
        movement = active[peak:trough].sum(axis=0)
        difference = revised.sum(axis=0)
        lowest = int(np.argmin(movement[:, 0]))
        worst = int(np.argmin(difference[:, 0]))
        top = int(np.argmax(difference[:, 0]))
        attribution.append(
            [
                tag,
                index,
                chosen + 1,
                baseline.sum(),
                new.sum(),
                increments.sum(),
                max(dd) * 100,
                max(1.0 - control_total / np.maximum.accumulate(control_total)) * 100,
                utc(clock[0] + peak * 3600),
                utc(clock[0] + trough * 3600),
                control_total[trough] - control_total[peak],
                path[trough] - path[peak],
                p.symbols[lowest],
                *movement[lowest, :4].tolist(),
                p.symbols[worst],
                difference[worst, 0],
                p.symbols[top],
                difference[top, 0],
            ]
        )
        all_symbols.extend(
            [[tag, index, name, *difference[i, :4].tolist()] for i, name in enumerate(p.symbols)]
        )
        for i, flag in enumerate(mask):
            if not flag:
                continue
            row = i * SPAN
            end = min(len(clock), row + SPAN)
            diff = revised[row:end].sum(axis=0)
            lead = np.argsort(diff[:, 0])
            debt = active[row, :, 5]
            desired = prior[row, :, 6]
            active_name = [
                p.symbols[j] + " " + str(round(float(debt[j]), 1)) for j in np.where(abs(debt) > 1.0)[0]
            ]
            before_name = [
                p.symbols[j] + " " + str(round(float(desired[j]), 1)) for j in np.where(abs(desired) > 1.0)[0]
            ]
            for mode in ("受益最大", "损失最大"):
                idx = lead[-1] if mode == "受益最大" else lead[0]
                cases.append(
                    [
                        tag,
                        index,
                        utc(clock[row]),
                        end - row,
                        "、".join(active_name),
                        "、".join(before_name),
                        increments[row:end].sum(),
                        mode,
                        p.symbols[idx],
                        *diff[idx, :4].tolist(),
                        debt[idx],
                        desired[idx],
                        p.open[first + row, idx],
                        p.close[first + end - 1, idx],
                    ]
                )
    print(tag, len(attribution), flush=True)
    return attribution, cases, all_symbols


def main():
    dates = month_edges(timestamp("2023-01-01"), timestamp("2026-12-25"))
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(period, dates))
    data, examples, names = [sum((x[i] for x in results), []) for i in range(3)]
    write_csv(
        FOLDER / "drawdowns.csv",
        [
            "月份",
            "相位",
            "弱星期",
            "原净收益",
            "新净收益",
            "增量",
            "新回撤%",
            "原回撤%",
            "峰值 UTC",
            "谷底 UTC",
            "原期间净值变化",
            "新期间净值变化",
            "最大亏损合约",
            "期间贡献",
            "市场价格贡献",
            "资金费贡献",
            "成本贡献",
            "最大拖累",
            "拖累额",
            "最大改善",
            "改善额",
        ],
        data,
    )
    write_csv(
        FOLDER / "episodes.csv",
        [
            "月份",
            "相位",
            "调仓时点UTC",
            "小时数",
            "留存的仓位",
            "对照调仓后",
            "本段总增量",
            "类别",
            "合约",
            "增量",
            "价格变化",
            "资金费",
            "交易成本",
            "原留存名义金额",
            "新目标名义金额",
            "开盘价",
            "最后收盘",
        ],
        examples,
    )
    write_csv(
        FOLDER / "coins.csv", ["月份", "相位", "合约", "增量", "价格增量", "资金费节省", "成本节省"], names
    )
    print(len(data), len(examples), len(names))


if __name__ == "__main__":
    main()
