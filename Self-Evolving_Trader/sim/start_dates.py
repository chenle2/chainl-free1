from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .rate_audit import write_csv
from .rate_fit import month_edges
from .rotation_select import shift
from .validate_accounts import load_models, run


def starts(begin, end, durations):
    if begin != shift(begin, 0) or end != shift(end, 0) or begin >= end:
        raise ValueError("滚动评估起点和终点须为不同月份的第一天")
    if not durations or min(durations) < 1 or len(set(durations)) != len(durations):
        raise ValueError("持有期必须是互不重复的正整数")
    if shift(begin, max(durations)) > end:
        raise ValueError("完整行情短于指定的最长持有期")
    for left, _ in month_edges(begin, end):
        for months in durations:
            right = shift(left, months)
            if right <= end:
                yield months, left, right


def summarize(samples):
    grouped = {}
    rows = []
    for months, left, right, results in samples:
        hours = (right - left) // 3600
        for name, scenarios in results.items():
            normal = scenarios["0"]
            rates = [scenarios[k]["usdt_per_hour"] for k in ("0", "stress", "later")]
            if any(v["hours"] != hours for v in scenarios.values()) or not np.isfinite(rates).all():
                raise ValueError("结算时长或收益无效")
            rows.append(
                [
                    name,
                    months,
                    utc(left),
                    utc(right),
                    hours,
                    normal["net"],
                    *rates,
                    normal["max_dd_pct"],
                    normal["positive_days"],
                    normal["days"],
                    normal["fees"],
                    normal["funding"],
                    normal["average_nominal"],
                    normal["stopped"],
                ]
            )
            grouped.setdefault((months, name), []).append(
                rates + [normal["max_dd_pct"], int(bool(normal["stopped"])), normal["net"], hours]
            )
    summary = []
    for (months, name), points in sorted(grouped.items()):
        speed, stress, later, dd, failures, net, count = np.asarray(points).T
        summary.append(
            [
                name,
                months,
                len(speed),
                int(np.sum(speed > 0)),
                float(net.sum() / count.sum()),
                float(np.median(speed)),
                float(np.quantile(speed, 0.1)),
                float(speed.min()),
                float(speed.max()),
                float(np.median(stress)),
                float(np.median(later)),
                float(np.median(dd)),
                float(dd.max()),
                int(failures.sum()),
            ]
        )
    return rows, summary


def evaluate(roots, learning, models, marks, periods):
    for months, left, right in periods:
        result = run(roots, learning, models, left, right, marks, False)
        print("window", months, utc(left)[:7], utc(right)[:7], flush=True)
        yield months, left, right, result


def distribute(windows, workers):
    if workers < 1:
        raise ValueError("回放进程数须为正整数")
    batches = [[] for _ in range(min(workers, len(windows)))]
    load = [0] * len(batches)
    for window in sorted(windows, key=lambda x: -x[0]):
        index = min(range(len(load)), key=load.__getitem__)
        batches[index].append(window)
        load[index] += window[0]
    return batches


def complete_batch(roots, learning, models, marks, windows):
    return list(evaluate(roots, learning, models, marks, windows))


def run_windows(roots, learning, models, marks, periods, workers):
    windows = list(periods)
    batches = distribute(windows, workers)
    if len(batches) <= 1:
        yield from evaluate(roots, learning, models, marks, windows)
        return
    work = partial(complete_batch, roots, learning, models, marks)
    with ProcessPoolExecutor(max_workers=len(batches), mp_context=get_context("spawn")) as pool:
        outcomes = {row[:3]: row[3] for batch in pool.map(work, batches) for row in batch}
    for window in windows:
        yield (*window, outcomes[window])


def export(root, rows, summary):
    root.mkdir(parents=True, exist_ok=True)
    write_csv(
        root / "starts.csv",
        [
            "模拟账户",
            "完整月数",
            "起始 UTC",
            "截至 UTC（不含）",
            "自然小时",
            "净收益 USDT",
            "每小时净收益 USDT",
            "提高成本每小时",
            "信号延迟一小时每小时",
            "最大回撤 %",
            "盈利天数",
            "总天数",
            "成交成本 USDT",
            "资金费净支出 USDT",
            "平均名义持仓 USDT",
            "净值耗尽 UTC",
        ],
        rows,
    )
    write_csv(
        root / "summary.csv",
        [
            "模拟账户",
            "完整月数",
            "启动月份数",
            "盈利起点数",
            "按时长加权每小时净收益 USDT",
            "每小时净收益中位数",
            "每小时净收益第10百分位",
            "最低每小时",
            "最高每小时",
            "提高成本每小时中位数",
            "信号延迟一小时每小时中位数",
            "最大回撤中位数 %",
            "最差最大回撤 %",
            "净值耗尽起点数",
        ],
        summary,
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--market", nargs=2, action="append", required=True)
    cli.add_argument("--predictions", nargs=2, action="append", required=True)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--groups", nargs="+", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--marks", type=Path, required=True)
    cli.add_argument("--months", type=int, nargs="+", default=[1, 3, 6, 12])
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    roots = {int(y): Path(p) for y, p in args.market}
    learning = {int(y): Path(p) for y, p in args.predictions}
    marks = {timestamp(k[:10]): args.marks for k in json.loads((args.marks / "manifest.json").read_text())}
    revisions, models = load_models(args.models, args.groups)
    if len({m["capital"] for m in models.values()}) != 1:
        cli.error("各账户的起始本金需要相同")
    periods = starts(args.start, args.end, args.months)
    tables = summarize(run_windows(roots, learning, models, marks, periods, args.workers))
    export(args.output, *tables)
    atomic_json(args.output / "versions.json", revisions)


if __name__ == "__main__":
    main()
