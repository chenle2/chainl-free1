from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
from assemble import ROOT
from without_lab import TRAIN, ASSET, BASE, SOURCES as POOLS
from dataclasses import replace
from sim.engine import ExecutionCosts
from sim.group_ledger import frozen
from live_confirmation import BASES, PREFIX
from pressure_price import prices
from sim.basket import timestamp
from sim.execution_prices import Pricing
from sim.rate_audit import trace_offset, write_csv
from sim.validate_accounts import load_models, periods

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "carry-share"))
from study import CACHE as BASE_CACHE

CACHE = {**BASE_CACHE, 2026: TRAIN}

HOME = BASE / "models"
NAMES = [prefix + name for name in BASES for prefix in ("", PREFIX)]
START = timestamp("2026-01-01")
STOP = timestamp("2026-12-25")


def path(spec):
    name, windows, seconds, lags, verify = spec
    book = prices(START, seconds)
    _, models = load_models(HOME, [name])
    model = models[name]
    target = {}
    controls = {(cap, phase): 10000.0 for cap in ("固定", "复投") for phase in windows}
    for sample in periods(POOLS, CACHE, models, START, STOP, {}):
        assert ASSET not in sample.view.panel.symbols
        for phase in windows:
            proposed = sample.plan(name, phase, 1)
            target[sample.start, phase] = (sample.view.panel.symbols, *proposed)
            for cap in ("固定", "复投"):
                plan = replace(sample, models={name: dict(sample.models[name], reinvest=cap == "复投")})
                nav = controls[cap, phase]
                net, _, minimum, failed = plan.settle(
                    name, phase, 1, ExecutionCosts(**model["scenario"]["costs"]), nav, proposed
                )
                assert failed == len(net) and minimum > 0.0
                controls[cap, phase] += float(net.sum())
    data = []
    gaps = []
    day_rows = []
    instruments = []
    mechanisms = []
    known = {(name, k, i): (x - 10000.0) / 8592 for (k, i), x in controls.items()}
    for phase in windows:

        def plan(view, first):
            key = int(view.panel.time[first - phase])
            ids, table, step = target[key, phase]
            assert ids == view.panel.symbols and step == 6
            return table, step

        for cap in ("固定", "复投"):
            settings = dict(model, reinvest=cap == "复投")
            if verify:
                raw, _, _ = trace_offset(POOLS, settings, START, STOP, plan, None, None, phase)
                np.testing.assert_allclose(
                    sum(x[1] for x in raw) / len(raw), known[name, cap, phase], atol=1.0e-7
                )
            for lag in lags:
                source = Pricing(book, model["scenario"]["costs"], lag, 20.0)
                ledger, orders, by_contract = trace_offset(
                    POOLS, settings, START, STOP, plan, None, source, phase
                )
                assert len(ledger) == 8592 and len(orders) == len(source.records)
                result = np.array([row[1] for row in ledger])
                assert np.isclose(sum(by_contract.values()), result.sum())
                days = result.reshape(-1, 24).sum(1)
                nav = np.r_[10000.0, 10000.0 + np.cumsum(result)]
                highest = np.maximum.accumulate(nav)
                dd = 100 * np.max(1.0 - nav / highest)
                delays = [
                    timestamp(row[5]) - timestamp(row[0])
                    for row in source.records
                    if row[5] and timestamp(row[0]) % 3600 == 0
                ]
                if delays:
                    assert min(delays) >= lag
                row = [
                    name,
                    cap,
                    phase,
                    lag,
                    seconds,
                    len(result),
                    known[name, cap, phase],
                    result.mean(),
                    dd,
                    result.sum(),
                    sum(r[4] for r in orders),
                    sum(r[5] for r in ledger),
                    len(orders),
                    len(source.missing),
                    source.totals.get("estimated", 0.0),
                    sum(days > 0),
                    (result.sum() - np.sort(days)[-3:].sum()) / len(result),
                    np.mean([r[3] for r in ledger]),
                    max(delays, default=0),
                    np.quantile(delays, 0.95) if delays else None,
                ]

                data.append(row)
                for symbol, net in by_contract.items():
                    instruments.append([name, cap, phase, lag, symbol, net])
                for day in range(358):
                    block = ledger[day * 24 : day * 24 + 24]
                    day_rows.append(
                        [
                            name,
                            cap,
                            phase,
                            lag,
                            block[0][0][:10],
                            sum(r[1] for r in block),
                            np.mean([r[3] for r in block]),
                            sum(r[4] for r in block),
                            sum(r[5] for r in block),
                        ]
                    )
                for market in source.counts:
                    sample = [v for v in source.records if v[4] == market]
                    mechanisms.append(
                        [
                            name,
                            cap,
                            phase,
                            lag,
                            market,
                            source.counts[market],
                            source.totals[market],
                            sum(r[7] for r in sample),
                        ]
                    )
                for stamp, asset, qty, mark in source.missing:
                    gaps.append([name, stamp, asset, qty, mark])
        print(name[:18], phase, len(data), len(gaps), flush=True)
    return data, gaps, day_rows, instruments, mechanisms


def main(args):
    samples = []
    days = []
    contracts = []
    methods = []
    by_day = defaultdict(dict)
    profiles = tuple(range(6))
    jobs = [
        (name, profiles[part :: args.partitions], args.seconds, args.lags, args.verify)
        for part in range(args.partitions)
        for name in NAMES
    ]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for report, missing, d, c, types in pool.map(path, jobs):
            days.extend(d)
            contracts.extend(c)
            methods.extend(types)
            samples += report
            for rec in missing:
                key = rec[2] + "_" + rec[1][:10]
                group = rec[1], rec[3] > 0
                if group not in by_day[key] or abs(by_day[key][group][3]) < abs(rec[3]):
                    by_day[key][group] = rec
    assert len(samples) == len(profiles) * len(NAMES) * 2 * len(args.lags)
    columns = [
        "模型",
        "仓位",
        "月初首笔小时",
        "延迟秒数",
        "最长匹配秒数",
        "总小时",
        "原模型每小时",
        "按盘口及成交量回放每小时",
        "最大回撤 %",
        "累计净收益",
        "交易成本",
        "资金费净支出",
        "成交数",
        "未匹配数",
        "未匹配金额",
        "盈利天数",
        "最佳三日归零每小时",
        "平均持仓",
        "最长等待秒",
        "等待第95百分位",
    ]
    head = ["策略", "仓位", "启动小时", "延迟秒"]
    write_csv(ROOT / (args.key + ".csv"), columns, samples)
    write_csv(
        ROOT / (args.key + "-days.csv"),
        [*head, "UTC 自然日", "净收益", "平均名义持仓", "当日成交成本", "资金费净支出"],
        days,
    )
    write_csv(ROOT / (args.key + "-coins.csv"), [*head, "合约", "净损益"], contracts)
    write_csv(ROOT / (args.key + "-source.csv"), [*head, "定价来源", "笔数", "名义额", "交易成本"], methods)
    assert len(days) == len(samples) * 358
    source = Path("evaluations/settled/carry-share/execution") / (args.key + "-requests.json")
    frozen(source, {k: list(v.values()) for k, v in by_day.items()})
    print(
        "totals",
        len(samples),
        sum(r[12] for r in samples),
        sum(r[13] for r in samples),
        len(by_day),
        sum(map(len, by_day.values())),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("key")
    cli.add_argument("--lags", type=int, nargs="+", default=[0, 60, 180])
    cli.add_argument("--partitions", type=int, choices=[1, 2, 3], default=2)
    cli.add_argument("--seconds", type=int, default=300)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--workers", type=int, choices=[1, 2], required=True)
    main(cli.parse_args())
