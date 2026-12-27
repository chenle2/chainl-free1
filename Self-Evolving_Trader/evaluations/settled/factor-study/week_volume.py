from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np

from sim.basket import utc, timestamp
from sim.rate_audit import write_csv
from sim.execution_prices import Pricing
from sim.group_ledger import frozen
from sim.rate_fit import month_edges
from weekday_check import sample_month, FOLDER, MODEL
from weekday_orders import keep
from weekly_reprice import traced, TAGS, arms

from weekday_extra import NAMES, arms_extended
from minute_table import MinuteSource, OUT, RULE
from sim.group_ledger import read

ROOT = OUT / "weekday"


def comparison(period):
    a, b, tag, seconds, phases, delays = period
    t, market, raw = sample_month((a, b))
    assert seconds == RULE["duration"] * 60 and read(OUT / f"verified-{t[:4]}.json")["issues"] == 0
    samples = MinuteSource()
    grid = market.view.panel.time[market.initial :]
    missing = defaultdict(dict)
    results = []
    sources = []
    coins = []
    extras = arms_extended(market, raw)
    days = []
    with (FOLDER / "baseline.csv").open(encoding="utf-8-sig") as file:
        spec = {(int(r[1]), r[2]): float(r[5]) for r in list(csv.reader(file))[1:] if r[0] == t}
    with (FOLDER / "extended-orders.csv").open(encoding="utf-8-sig") as f:
        spec.update({(int(r[1]), r[2]): float(r[5]) for r in list(csv.reader(f))[1:] if r[0] == t})
    plans = ("原调仓", "弱日跳过", "保留首次调仓", *NAMES)
    for phase in phases:
        for idx, style in enumerate((*TAGS, *NAMES)):
            portfolio = extras[style] if idx >= 3 else raw
            status = arms(grid, t, phase, min(2, idx))
            primal = spec[phase, plans[idx]]
            cloud = (int(grid[phase]), int(status.sum()))
            initial, _, _ = traced(market.view, MODEL, a, b, portfolio, status, None, phase, 10000.0)
            if abs(sum(line[1] for line in initial) - primal) > 1.0e-6:
                raise ValueError((t, phase, style, "参考账本复算不一致"))
            for delay in delays:
                prices = Pricing(samples, MODEL["scenario"]["costs"], delay, 20.0)
                ledger, trades, attribution = traced(
                    market.view, MODEL, a, b, portfolio, status, prices, phase, 10000.0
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
                counts = [prices.counts[x] for x in ("minute", "close", "extended", "estimated", "expired")]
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
                for sym, profit in attribution.items():
                    if profit != 0.0:
                        coins.append([t, phase, style, delay, sym, profit])
                signature = hashlib.sha256(repr(prices.records).encode()).hexdigest()
                sources.append([t, phase, style, delay, signature, *counts])
    print(t, len(results), sum(row[14] for row in results), len(missing), flush=True)
    return results, sources, days, coins, {k: list(v.values()) for k, v in missing.items()}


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
    total, logs, daily, coins = [sum([piece[j] for piece in output], []) for j in range(4)]
    assert len(total) == len(logs) == len(tasks) * len(selected) * len(delays) * 5
    missing = {k: v for row in output for k, v in row[4].items()}
    frozen(ROOT / (args.tag + "-incomplete.json"), missing)
    source = ["首分钟", "预定平仓", "多分钟", "容量受限估价", "到期"]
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
    write_csv(ROOT / (args.tag + "-coins.csv"), [*header, "币种", "净收益"], coins)
    print(args.tag, len(total), sum(x[8] for x in total), sum(x[14] for x in total), len(missing))


if __name__ == "__main__":
    main()
