from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import readonly, timestamp, utc
from .engine import ExecutionCosts
from .net_rate import weights
from .position_signals import INTERVALS, combined, grid, load
from .rate_fit import month_edges, sample, simulate


def variants(baselines, indicators):
    intervals = (6, 12, 24, 48, 72)
    controls = (
        ("momentum", "both", 2),
        ("asymmetry", "short", 4),
        ("relative", "long", 4),
    )
    for name, side, count in controls:
        neutral = weights(baselines[name], 1, side, count)
        for interval in intervals:
            yield (
                dict(
                    base=name,
                    mode=side,
                    k=count,
                    stride=interval,
                    feature="none",
                    scale=0.0,
                ),
                neutral,
            )
    for params, desired in grid(baselines, indicators):
        for interval in intervals:
            yield dict(params, stride=interval), desired


def required_archives(view, first, lag):
    start = first - 1 - lag - max(INTERVALS)
    stop = len(view.panel.time) - 1 - lag
    if lag < 0 or start < 0 or stop <= first:
        raise ValueError("持仓数据的预热或评估时间不足")
    days = view.panel.time[start:stop] // 86400 * 86400
    return {
        (symbol, int(day))
        for j, symbol in enumerate(view.panel.symbols)
        for day in np.unique(days[view.live[start:stop, j]])
    }


def check_archives(view, first, lag, path):
    needed = required_archives(view, first, lag)
    if not needed:
        raise ValueError("评估区间没有可交易合约")
    dates = [day for _, day in needed]
    with closing(readonly(path)) as db:
        completed = set(
            db.execute("SELECT symbol, day FROM readings WHERE day BETWEEN ? AND ?", (min(dates), max(dates)))
        )
    pending = needed - completed
    if pending:
        symbol, day = min(pending, key=lambda row: (row[1], row[0]))
        raise ValueError(f"{len(pending)} 份持仓档案尚未处理，最早为 {symbol} {utc(day)}")


def observation_window(observations, first, lag):
    start = first - 1 - lag
    stop = len(observations.time) - 1 - lag
    if lag < 0 or start < max(INTERVALS) or stop <= start:
        raise ValueError("持仓指标的历史长度或决策时间有误")
    entries = observations.entries[start - max(INTERVALS) : stop]
    supported = np.isfinite(entries).all(axis=2)
    enabled = supported[max(INTERVALS) :]
    return dict(
        fraction=float(supported.mean()),
        current=float(enabled.mean()),
        active_hours=int((enabled.sum(axis=1) >= 0.8 * enabled.shape[1]).sum()),
        hours=len(enabled),
        symbols={name: float(p) for name, p in zip(observations.symbols, enabled.mean(axis=0))},
        first=utc(observations.time[start - max(INTERVALS)]),
        last=utc(observations.time[stop - 1]),
        source=hashlib.sha256(entries.tobytes()).hexdigest(),
    )


def assess(view, first, observations, config, costs):
    baseline, signals = combined(view.panel, observations)
    principal = config["capital"]
    names = []
    values = []
    for rule, desired in variants(baseline, signals):
        trials = []
        for offset in config["offsets"]:
            net, dd, fees, carry, orders, volume, peak, gross = simulate(
                view,
                desired,
                first + offset,
                rule["stride"],
                principal,
                principal,
                costs,
                config["lag"],
                config["threshold"],
            )
            trials.append((net.sum(), dd, fees, carry, orders, volume, peak, gross / len(net)))
        names.append(rule)
        values.append(trials)
    matrix = np.asarray(values)
    if not np.isfinite(matrix).all() or matrix[:, :, -2].max() > 1.00001:
        raise ValueError("头寸或损益异常")
    return names, matrix


def run(roots, path, output, start, end, offsets, principal, minimum):
    output.mkdir(exist_ok=True, parents=True)
    if not offsets or len(set(offsets)) != len(offsets) or min(offsets) < 0:
        raise ValueError("起始偏移必须为互不重复的非负小时数")
    registry = output / "rules.json"
    config = dict(
        offsets=offsets,
        capital=principal,
        market_count=20,
        lag=1,
        threshold=0.005,
        observations=str(path),
        lookback=max(INTERVALS),
    )
    for left, right in month_edges(start, end):
        period = utc(left)[:7]
        view, first = sample(roots[int(period[:4])], "20", left, right)
        check_archives(view, first, config["lag"], path)
        readings = load(path, view.panel)
        if first + max(offsets) >= len(view.panel.time):
            raise ValueError("启动时间超出评估区间")
        coverage = observation_window(readings, first, config["lag"])
        if coverage["fraction"] < minimum:
            raise ValueError(f"{period} 已取得的持仓指标覆盖率 {coverage['fraction']:.3%}")
        names, matrix = assess(view, first, readings, config, ExecutionCosts(4.0, 1.0, 5.0))
        if registry.exists() and json.loads(registry.read_text()) != names:
            raise ValueError("研究组合目录中已有不同规则")
        if not registry.exists():
            atomic_json(registry, names)
        tmp = output / f"{period}.tmp"
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                start=left,
                end=right,
                results=matrix,
                offsets=offsets,
                config=json.dumps(config),
                coverage=json.dumps(coverage),
                source=coverage["source"],
            )
        tmp.replace(output / f"{period}.npz")
        print(
            period,
            len(names),
            coverage["active_hours"],
            coverage["hours"],
            round(coverage["fraction"], 5),
            flush=True,
        )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--market", nargs=2, action="append", required=True)
    cli.add_argument("--metrics", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--offsets", type=int, nargs="+", default=[0, 5, 11, 18, 29, 43])
    cli.add_argument("--capital", type=float, default=10000.0)
    cli.add_argument("--minimum", type=float, default=0.9)
    args = cli.parse_args()
    roots = {int(year): Path(path) for year, path in args.market}
    run(
        roots,
        args.metrics,
        args.output,
        args.start,
        args.end,
        args.offsets,
        args.capital,
        args.minimum,
    )


if __name__ == "__main__":
    main()
