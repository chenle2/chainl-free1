from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np

from sim.basket import utc, timestamp
from sim.rate_audit import estimate, write_csv
from sim.execution_prices import Pricing
from sim.group_ledger import frozen
from sim.rate_fit import month_edges
from weekday_check import sample_month, FOLDER, MODEL
from weekday_orders import keep, DEST
from weekday_protection import CHOICES
from weekday_gaps import sample_folder


def traced(market, model, begin, end, raw, scheduled_weights, reprice, phase, balance):
    if type(phase) is not int or phase < 0:
        raise ValueError("月初推迟时间必须是非负整数小时")
    unit = model["capital"]
    cost = model["scenario"]["costs"]
    capital = balance
    rows = []
    trades = []
    contributions = {}
    for lo, hi in month_edges(begin, end):
        view = market
        p = view.panel
        before = 40 * 24
        if before + phase >= len(p.time):
            raise ValueError("首笔交易已超过月度评估区间")
        decisions = raw
        increments = np.broadcast_to(p.ticks, p.open.shape)
        previous = p.close[before - 1]
        held = np.zeros(len(p.symbols))
        reserve = np.zeros_like(held)
        for k, ts in enumerate(p.time[before:]):
            i = before + k
            op, close = p.open[i], p.close[i]
            tick = increments[i]
            cutoff = i - 1 - model["lag_hours"]
            volume = view.volume[cutoff]
            funding = held * p.funding[i]
            prior = held * (op - previous) + reserve - funding
            available = max(0.0, capital)
            limit = 0.98 * (available if model.get("reinvest") else min(available, unit))
            valid = view.live[i]
            q = held.copy()
            amounts = held * previous
            gross = np.sum(abs(amounts))
            scheduled = bool(scheduled_weights[k])
            if scheduled or gross > available:
                w = decisions[cutoff] if scheduled else amounts / gross
                cap = np.minimum(volume * 0.0025, limit * 0.25)
                targets = np.clip(w * limit, -cap, cap)
                same = (amounts * targets > 0) & (abs(targets - amounts) < model["threshold"] * limit)
                targets[same] = amounts[same]
                targets[~valid] = 0.0
                scale = min(1.0, limit / max(1.0e-9, np.sum(abs(targets))))
                unchanged = (scale >= 1.0 - 1.0e-12) & (targets == amounts)
                targets *= scale
                q = np.sign(targets) * np.floor(abs(targets) / op / view.step + 1.0e-9) * view.step
                q[(abs(q) < view.minimum) | (abs(q) * op < view.min_amount)] = 0.0
                safe = abs(held) * op <= abs(targets) * (1 + min(model["threshold"], 0.01))
                q[unchanged & safe] = held[unchanged & safe]
            q[~valid] = 0.0
            diff = abs(q - held)
            increase = (q * held >= 0.0) & (abs(q) > abs(held))
            excluded = (diff < view.minimum - 1e-6 * view.step) | (increase & (diff * op < view.min_amount))
            q[excluded] = held[excluded]
            trade = (q - held) * op
            fee = estimate(abs(trade), op, volume, tick, cost) + abs(trade) * 0.002 * (~valid)
            reserve = estimate(abs(q) * close, close, volume, tick, cost)
            if reprice is not None:
                for j in np.flatnonzero(abs(trade) > 1.0e-7):
                    fee[j] = reprice(
                        int(ts),
                        p.symbols[j],
                        float(q[j] - held[j]),
                        float(op[j]),
                        float(volume[j]),
                        float(fee[j]),
                        bool(valid[j]),
                    )
                if i + 1 == len(p.time):
                    for j in np.flatnonzero(q):
                        reserve[j] = reprice(
                            int(hi - 1),
                            p.symbols[j],
                            float(-q[j]),
                            float(close[j]),
                            float(volume[j]),
                            float(reserve[j]),
                            True,
                        )
            net = prior + q * (close - op) - fee - reserve
            capital += net.sum()
            for j in np.flatnonzero(abs(trade) > 1.0e-7):
                trades.append(
                    [
                        utc(ts),
                        p.symbols[j],
                        float(q[j] - held[j]),
                        float(op[j]),
                        float(fee[j]),
                        float(volume[j]),
                        float(tick[j]),
                    ]
                )
            for s, v in zip(p.symbols, net):
                contributions[s] = contributions.get(s, 0.0) + float(v)
            rows.append(
                [
                    utc(ts),
                    float(net.sum()),
                    float(capital),
                    float(abs(q) @ close),
                    float(fee.sum()),
                    float(funding.sum()),
                    float(reserve.sum()),
                ]
            )
            held = q
            previous = close
        for j in np.flatnonzero(abs(held) > 0):
            trades.append(
                [
                    utc(hi - 1),
                    p.symbols[j],
                    float(-held[j]),
                    float(previous[j]),
                    float(reserve[j]),
                    float(volume[j]),
                    float(tick[j]),
                ]
            )
    return rows, trades, contributions


TAGS = ("按期调仓", "避开本起点弱日", "共同弱日首次保留")
ROOT = FOLDER / "prices"


def arms(grid, t, phase, key):
    day = (grid // 86400 + 3) % 7
    active = (np.arange(len(grid)) >= phase) & ((np.arange(len(grid)) - phase) % 48 == 0)
    if key == 0:
        return active
    weak = CHOICES[t, phase][key - 1]
    allowed = active & (day != weak)
    if key == 2:
        allowed[phase] = True
    return allowed


def comparison(period):
    a, b, tag, seconds, phases, delays = period
    t, market, raw = sample_month((a, b))
    samples = sample_folder(int(t[:4]), t, seconds)
    grid = market.view.panel.time[market.initial :]
    missing = defaultdict(dict)
    results = []
    sources = []
    logs = []
    days = []
    with (FOLDER / "baseline.csv").open(encoding="utf-8-sig") as file:
        spec = {(int(r[1]), r[2]): float(r[5]) for r in list(csv.reader(file))[1:] if r[0] == t}
    plans = ("原调仓", "弱日跳过", "保留首次调仓")
    for phase in phases:
        for idx, style in enumerate(TAGS):
            status = arms(grid, t, phase, idx)
            primal = spec[phase, plans[idx]]
            cloud = (int(grid[phase]), int(status.sum()))
            initial, _, _ = traced(market.view, MODEL, a, b, raw, status, None, phase, 10000.0)
            if abs(sum(line[1] for line in initial) - primal) > 1.0e-6:
                raise ValueError((t, phase, style, "参考账本复算不一致"))
            for delay in delays:
                prices = Pricing(samples, MODEL["scenario"]["costs"], delay, 20.0)
                ledger, trades, attribution = traced(
                    market.view, MODEL, a, b, raw, status, prices, phase, 10000.0
                )
                pnl = np.array([x[1] for x in ledger])
                nav = 10000.0 + np.r_[0.0, pnl.cumsum()]
                dd = 1.0 - nav / np.maximum.accumulate(nav)
                if (
                    len(trades) != len(prices.records)
                    or len(ledger) != len(grid)
                    or abs(sum(attribution.values()) - pnl.sum()) > 1.0e-6
                    or nav.min() <= 0.0
                ):
                    raise ValueError((t, phase, style, delay, "复核账本异常"))
                for stamp, sym, quantity, base in prices.missing:
                    keep(missing, stamp, sym, quantity, base, style)
                counts = [prices.counts[x] for x in ("book", "tape", "extended", "estimated", "expired")]
                assert sum(counts) == len(trades)
                lead = [
                    timestamp(x[5]) - timestamp(x[0])
                    for x in prices.records
                    if x[5] and timestamp(x[0]) % 3600 == 0
                ]
                if lead and min(lead) < delay:
                    raise ValueError("成交时间提前")
                debit = sum(tr[4] for tr in trades)
                funding = sum(tr[5] for tr in ledger)
                results.append(
                    [
                        t,
                        phase,
                        style,
                        delay,
                        len(grid),
                        primal,
                        pnl.sum(),
                        dd.max() * 100,
                        len(trades),
                        debit,
                        funding,
                        *counts,
                        max(lead, default=None),
                        cloud[1],
                        seconds,
                    ]
                )
                for i, value in enumerate(pnl.reshape(-1, 24).sum(1)):
                    days.append([t, phase, style, delay, utc(a + i * 86400)[:10], float(value)])
                signature = hashlib.sha256(repr(prices.records).encode()).hexdigest()
                sources.append([t, phase, style, delay, signature, *counts])
    print(t, len(results), sum(row[14] for row in results), len(missing), flush=True)
    return results, sources, days, {k: list(v.values()) for k, v in missing.items()}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("year", type=int)
    cli.add_argument("seconds", type=int, choices=(300, 900))
    cli.add_argument("workers", type=int)
    cli.add_argument("--phases", type=int, nargs="+")
    cli.add_argument("--lags", type=int, nargs="+")
    cli.add_argument("--months", type=int, nargs="+")
    args = cli.parse_args()
    if not args.tag.startswith("week" + str(args.year) + "-") or args.year not in (2024, 2025, 2026):
        raise ValueError("回放批次错误")
    ROOT.mkdir(exist_ok=True)
    selected = list(range(48)) if args.phases is None else args.phases
    delays = [0, 60, 180] if args.lags is None else args.lags
    y = args.year
    limits = month_edges(timestamp(f"{y}-01-01"), min(timestamp(f"{y + 1}-01-01"), timestamp("2026-12-25")))
    tasks = [
        (lo, hi, args.tag, args.seconds, selected, delays)
        for lo, hi in limits
        if args.months is None or int(utc(lo)[5:7]) in args.months
    ]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        output = list(pool.map(comparison, tasks))
    total, logs, daily = [sum([piece[j] for piece in output], []) for j in range(3)]
    missing = {k: v for row in output for k, v in row[3].items()}
    frozen(DEST / (args.tag + "-requests.json"), missing)
    source = ["盘口", "成交带", "延伸成交", "估价", "到期"]
    header = ["月份", "启动", "方案", "延迟"]
    write_csv(
        ROOT / (args.tag + ".csv"),
        [
            *header,
            "时长",
            "参考净收益",
            "重算净收益",
            "回撤%",
            "订单数",
            "交易扣减",
            "资金费",
            *source,
            "最大偏移秒",
            "调仓次数",
            "报价窗口",
        ],
        total,
    )
    write_csv(ROOT / (args.tag + "-daily.csv"), [*header, "日期", "净收益"], daily)
    write_csv(ROOT / (args.tag + "-sources.csv"), [*header, "成交记录SHA256", *source], logs)
    print(args.tag, len(total), sum(x[8] for x in total), sum(x[14] for x in total), len(missing))


if __name__ == "__main__":
    main()
