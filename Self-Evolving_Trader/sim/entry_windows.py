from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .basket import timestamp, utc
from .engine import ExecutionCosts
from .rate_audit import write_csv
from .validate_accounts import load_models, periods


def schedules(months):
    stream = iter(months)
    current = next(stream)
    for following in stream:
        if current.end != following.start:
            raise ValueError("跨月结算时间不连续")
        yield current, following
        current = following
    yield current, None


def paths(current, following, name, phase, costs, horizon, cache):
    model = current.models[name]
    capital = model["capital"]
    lead = model["lag_hours"]
    result = []
    plans = {}
    for slip, lag in costs:
        if lag not in plans:
            plans[lag] = current.plan(name, phase, lead + lag)
        pnl = current.settle(name, phase, lead + lag, slip, capital, plans[lag])[0]
        first = pnl[phase : phase + horizon]
        missing = horizon - len(first)
        balance = capital + float(first.sum())
        if missing == 0 or following is None:
            result.append(first)
            continue
        count = min(missing, (following.end - following.start) // 3600)
        if balance <= 1.0e-7:
            result.append(np.r_[first, np.zeros(count)])
            continue
        if (name, lag) not in cache:
            cache[name, lag] = following.plan(name, 0, lead + lag)
        extra = following.settle(name, 0, lead + lag, slip, balance, cache[name, lag])[0]
        result.append(np.r_[first, extra[:count]])
    return np.stack(result)


def scan(months, models, hour, durations):
    horizons = np.asarray(durations, dtype=np.int64)
    if not 0 <= hour < 24 or len(set(durations)) != len(durations):
        raise ValueError("启动时点无效或持有期重复")
    if not len(horizons) or np.min(horizons) < 1 or np.max(horizons) > 28 * 24:
        raise ValueError("单次评估须为 1 至 672 小时")
    charges = {}
    for name, model in models.items():
        normal = ExecutionCosts(**model["scenario"]["costs"])
        charges[name] = [(normal, 0), (ExecutionCosts(10, 3, 5), 0), (normal, 1)]
    dates = []
    net = []
    drawdown = []
    for current, following in schedules(months):
        if current.start % 86400 or current.end % 86400:
            raise ValueError("按日启动需提供完整自然日")
        continuation = {}
        for first in range(current.start + hour * 3600, current.end, 86400):
            phase = (first - current.start) // 3600
            count = (current.end - first) // 3600
            if following is not None:
                count += (following.end - following.start) // 3600
            eligible = horizons <= count
            if not eligible.any():
                continue
            indices = horizons[eligible] - 1
            returns = np.full((len(models), 3, len(horizons)), np.nan)
            losses = np.full((len(models), len(horizons)), np.nan)
            for i, (name, model) in enumerate(models.items()):
                pnl = paths(current, following, name, phase, charges[name], int(horizons.max()), continuation)
                if not np.isfinite(pnl).all():
                    raise ValueError("短期净收益缺失")
                earnings = pnl.cumsum(axis=1)
                returns[i][:, eligible] = earnings[:, indices]
                high = np.maximum.accumulate(np.maximum(earnings[0], 0))
                fall = (high - earnings[0]) / (model["capital"] + high)
                losses[i, eligible] = np.maximum.accumulate(fall)[indices] * 100
            dates.append(first)
            net.append(returns)
            drawdown.append(losses)
        print(utc(current.start)[:7], len(dates), flush=True)
    if not net:
        raise ValueError("没有完整的持有期")
    return np.asarray(dates), np.stack(net), np.stack(drawdown)


def summary(dates, net, drawdown, groups, durations, begin, end):
    table = []
    for j, hours in enumerate(durations):
        active = (dates >= begin) & (dates + hours * 3600 <= end)
        if not active.any():
            continue
        sample = net[active, :, :, j] / hours
        if not np.isfinite(sample).all() or not np.isfinite(drawdown[active, :, j]).all():
            raise ValueError("所选评估时段缺乏完整的净值")
        for i, name in enumerate(groups):
            amount, stress, lag = sample[:, i].T
            table.append(
                [
                    name,
                    utc(begin),
                    utc(end),
                    hours,
                    len(amount),
                    int((amount > 0).sum()),
                    float(amount.mean()),
                    float(np.median(amount)),
                    float(np.quantile(amount, 0.1)),
                    float(amount.min()),
                    float(amount.max()),
                    float(stress.mean()),
                    float(lag.mean()),
                    float(drawdown[active, i, j].max()),
                    float((amount.sum() - max(0.0, amount.max())) / len(amount)),
                ]
            )
    return table


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--market", nargs=2, action="append", required=True)
    cli.add_argument("--predictions", nargs=2, action="append", required=True)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--groups", nargs="+", required=True)
    cli.add_argument("--marks", type=Path, nargs="+", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--utc-hour", type=int, default=22)
    cli.add_argument("--hours", type=int, nargs="+", default=[1, 6, 15, 24, 72, 168])
    cli.add_argument("--since", type=timestamp, nargs="+", default=[])
    args = cli.parse_args()
    if args.start >= args.end or any(not args.start < x < args.end for x in args.since):
        cli.error("起始日或子时段越界")
    sources = {int(year): Path(f) for year, f in args.market}
    learned = {int(year): Path(f) for year, f in args.predictions}
    marks = {timestamp(k[:10]): p for p in args.marks for k in json.loads((p / "manifest.json").read_text())}
    revisions, models = load_models(args.models, args.groups)
    if len({m["capital"] for m in models.values()}) != 1:
        cli.error("各组须使用相同的初始本金")
    samples = periods(sources, learned, models, args.start, args.end, marks)
    dates, net, drawdown = scan(samples, models, args.utc_hour, args.hours)
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    rows = []
    for begin in [args.start, *args.since]:
        rows.extend(summary(dates, net, drawdown, args.groups, args.hours, begin, args.end))
    np.savez_compressed(
        root / "paths.npz",
        time=dates,
        net=net,
        drawdown=drawdown,
        groups=args.groups,
        hours=args.hours,
        versions=json.dumps(revisions),
        scenarios=["standard", "stress", "later"],
    )
    write_csv(
        root / "summary.csv",
        [
            "账户",
            "起始日 UTC",
            "截至 UTC（不含）",
            "持有小时",
            "独立起算次数",
            "盈利次数",
            "平均每小时净收益 USDT",
            "每小时中位数",
            "第10百分位",
            "最差每小时",
            "最佳每小时",
            "成本压力每小时",
            "信号延迟每小时",
            "最差最大回撤 %",
            "最佳窗口按零计每小时",
        ],
        rows,
    )


if __name__ == "__main__":
    main()
