from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .depth_cost import check_sizes
from .execution_prices import Pricing, SampledPrices
from .liquid_panel import load_universe
from .net_rate import factors, rate_summary, signals
from .predicted import forecasts
from .rate_audit import trace_market, write_csv
from .ridge_signal import prepare, protected


def past_close(root, symbol, grid):
    start = int(grid[0])
    stop = int(grid[-1]) + 3600
    if not isinstance(root, dict):
        return load_universe(root, [symbol], start, stop).panel.close[:, 0]
    chunks = []
    cursor = start
    while cursor < stop:
        year = int(utc(cursor)[:4])
        end = min(stop, timestamp(f"{year + 1}-01-01"))
        chunk = load_universe(root[year], [symbol], cursor, end).panel
        chunks.append(chunk.close[:, 0])
        cursor = end
    result = np.concatenate(chunks)
    if len(result) != len(grid) or not np.all(np.diff(grid) == 3600):
        raise ValueError("历史参考价格的时间轴不连续")
    return result


def review_sizes(root, orders):
    if not isinstance(root, dict):
        return check_sizes(orders, json.loads((root / "pool.json").read_text())["meta"])
    groups = defaultdict(list)
    for order in orders:
        groups[int(order[0][:4])].append(order)
    return sum(review_sizes(root[y], rows) for y, rows in groups.items())


def account(root, model, dates, inputs, prices, excluded, idle):
    rule = model["spec"]["members"][0]

    def choice(view, first):
        frame = view.panel
        data = None
        if "regressor" in model:
            key = utc(frame.time[first])[:7]
            data = inputs(key, frame, first)
            value = protected(data, first, model["lag_hours"], rule)
        else:
            value = signals(factors(frame), rule)
        stride = rule["stride"]
        if any(
            k in model
            for k in ("market_recovery", "market_cycle", "short_guard", "neutral", "selloff", "direction")
        ):
            from .directional import hold
            from .portfolio_policy import market_allocation

            value = hold(value, first, model["lag_hours"], stride)
            reference = None
            if "market_cycle" in model:
                policy = model["market_cycle"]
                offset = policy["days"] * 86400
                reference = past_close(root, policy["symbol"], frame.time - offset)
            value, stride, *_ = market_allocation(
                view, value, stride, first, model["lag_hours"], model, reference, data
            )
        for symbol in excluded:
            if symbol in frame.symbols:
                value[:, frame.symbols.index(symbol)] = 0.0
        if idle:
            if 24 % stride or any(start % 86400 for start in idle):
                raise ValueError("日内压力测试必须在日界上有调仓时点")
            timestamps = frame.time + (1 + model["lag_hours"]) * 3600
            value[np.isin(timestamps // 86400 * 86400, idle)] = 0.0
        return value, stride

    history = []
    hours, orders, contribution = trace_market(root, model, dates[0], dates[1], choice, history, prices)
    small = review_sizes(root, orders)
    if len(orders) != sum(prices.counts.values()):
        raise ValueError("成交数量不一致")
    fees = sum(row[4] for row in orders)
    if not np.isclose(fees, sum(row[-1] for row in prices.records)):
        raise ValueError("交易成本核算错误")
    sequence = np.array([r[1] for r in hours])
    daily = sequence.reshape(-1, 24).sum(axis=1)
    if not np.isclose(sequence.sum(), sum(contribution.values())) or np.min([h[2] for h in hours]) <= 0:
        raise ValueError("净值或分项收益核算错误")
    turnover = sum(prices.totals.values())
    metrics = rate_summary(sequence, model["capital"])
    metrics.update(
        lag=prices.lag,
        reinvest=bool(model.get("reinvest")),
        fills=len(orders),
        matched=dict(prices.counts),
        missing=prices.totals.get("estimated", 0),
        turnover=turnover,
        reductions=small,
        fees=fees,
        funding=sum(r[5] for r in hours),
        contribution=contribution,
        average_nominal=float(np.mean([r[3] for r in hours])),
        min_adverse_equity=float(min(r[9] for r in history)),
        best_date=utc(dates[0] + int(np.argmax(daily)) * 86400)[:10],
        best_net=float(daily.max()),
        excluding_best=(metrics["net"] - daily.max()) / len(hours),
        excluding_three=(metrics["net"] - np.sort(daily)[-3:].sum()) / len(hours),
    )
    return hours, metrics


def run(root, learned, model_paths, dates, collection, output, delays, extra, excluded, idle):
    output.mkdir(exist_ok=True, parents=True)
    inventory = SampledPrices()
    for path in collection:
        inventory.store(path)
    inputs = {}

    def data(key, panel, start):
        if key not in inputs:
            inputs[key] = prepare(panel, forecasts(learned, key, panel, start))
        return inputs[key]

    results = {}
    gaps = defaultdict(dict)
    summary = []
    for model_path in model_paths:
        name = model_path.parent.name
        model = json.loads(model_path.read_text())
        for compound in (False, True):
            model["reinvest"] = compound
            key = name + ("-compound" if compound else "-fixed")
            results[key] = {}
            subfolder = output / key
            subfolder.mkdir(exist_ok=True)
            for lag in delays:
                prices = Pricing(inventory, model["scenario"]["costs"], lag, extra)
                hours, stats = account(root, model, dates, data, prices, excluded, idle)
                results[key][lag] = stats
                for date, symbol, delta, base in prices.missing:
                    slot = gaps[symbol + "_" + date[:10]]
                    previous = slot.get((date, delta > 0))
                    if not previous or abs(previous[3]) < abs(delta):
                        slot[date, delta > 0] = [key, date, symbol, delta, base]
                write_csv(
                    subfolder / f"hours-{lag}.csv",
                    [
                        "小时起点 UTC",
                        "净收益",
                        "结算净值",
                        "名义持仓金额",
                        "本小时交易成本",
                        "资金费净支出",
                        "估计平仓成本",
                    ],
                    hours,
                )
                write_csv(
                    subfolder / f"fills-{lag}.csv",
                    ["时间 UTC", "合约", "数量变化", "参考价", "来源", "采样时间 UTC", "采样价", "成本"],
                    prices.records,
                )
                summary.append(
                    [
                        key,
                        lag,
                        stats["hours"],
                        stats["fills"],
                        stats["matched"].get("book", 0),
                        stats["matched"].get("tape", 0),
                        stats["matched"].get("extended", 0),
                        len(prices.missing),
                        stats["missing"],
                        stats["net"],
                        stats["usdt_per_hour"],
                        stats["max_dd_pct"],
                        stats["fees"],
                        stats["funding"],
                        stats["average_nominal"],
                        stats["best_date"],
                        stats["best_net"],
                        stats["excluding_best"],
                        stats["excluding_three"],
                    ]
                )
                print(
                    key,
                    lag,
                    len(prices.missing),
                    round(stats["usdt_per_hour"], 5),
                    round(stats["max_dd_pct"], 3),
                    round(stats["average_nominal"]),
                    flush=True,
                )
    atomic_json(output / "summary.json", results)
    atomic_json(output / "missing.json", {k: list(v.values()) for k, v in gaps.items()})
    write_csv(
        output / "summary.csv",
        [
            "模拟账户",
            "成交延迟秒",
            "自然小时",
            "成交笔数",
            "盘口笔数",
            "聚合成交笔数",
            "延长成交窗口笔数",
            "估算笔数",
            "估算名义金额",
            "净收益 USDT",
            "每小时净收益 USDT",
            "最大回撤 %",
            "交易成本",
            "资金费净支出",
            "平均持仓金额",
            "最佳日 UTC",
            "最佳日净收益",
            "最佳日按零计每小时",
            "最佳三日按零计每小时",
        ],
        summary,
    )


def main():
    cli = argparse.ArgumentParser()
    sources = cli.add_mutually_exclusive_group(required=True)
    sources.add_argument("--state", type=Path)
    sources.add_argument("--market", nargs=2, action="append")
    cli.add_argument("--learned", type=Path, required=True)
    cli.add_argument("--models", type=Path, nargs="+", required=True)
    cli.add_argument("--samples", type=Path, nargs="+", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--lags", type=int, nargs="+", default=[0, 60, 180])
    cli.add_argument("--extra", type=float, default=20.0)
    cli.add_argument("--exclude", nargs="+", default=[])
    cli.add_argument("--idle", type=timestamp, nargs="+", default=[])
    args = cli.parse_args()
    run(
        args.state if args.state else {int(y): Path(p) for y, p in args.market},
        args.learned,
        args.models,
        (args.start, args.end),
        args.samples,
        args.output,
        args.lags,
        args.extra,
        args.exclude,
        args.idle,
    )


if __name__ == "__main__":
    main()
