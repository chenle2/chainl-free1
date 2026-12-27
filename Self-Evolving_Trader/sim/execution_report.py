from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .depth_cost import load_rows
from .net_rate import rate_summary
from .rate_audit import write_csv


def realized_path(folder, lag, principal):
    raw = load_rows(folder / "hours.csv")
    start = timestamp(raw[0][0])
    pnl = np.array([float(entry[1]) for entry in raw], dtype=float)
    change = np.zeros(len(pnl))
    expected = json.loads((folder / "depth.json").read_text())[str(lag)]
    trades = load_rows(folder / f"depth-{lag}.csv")
    if len(trades) != expected["trades"]:
        raise ValueError("价格复核笔数不符")
    for trade in trades:
        idx = (timestamp(trade[0]) - start) // 3600
        if not 0 <= idx < len(pnl):
            raise ValueError("成交时刻超出复核时间")
        change[idx] += float(trade[-2]) - float(trade[-1])
    actual = pnl + change
    summary = rate_summary(actual, principal)
    for field in ("net", "usdt_per_hour", "max_dd_pct", "days", "hours", "positive_days"):
        if not np.isclose(summary[field], expected[field], atol=1e-7):
            raise ValueError(f"修正账本与汇总不一致 {field}")
    return start, actual


def sensitivity(values, first, indices):
    daily = values.reshape(-1, 24).sum(axis=1)
    if not len(daily) or len(daily) != indices.shape[1]:
        raise ValueError("按日重采样需要完整的自然日")
    winners = np.argsort(-daily, kind="stable")
    per_hour = daily[indices].mean(axis=1) / 24
    return dict(
        best_day=utc(first + int(winners[0]) * 86400)[:10],
        best_net=float(daily[winners[0]]),
        ex_day=float((daily.sum() - daily[winners[0]]) / len(values)),
        ex_three=float((daily.sum() - daily[winners[:3]].sum()) / len(values)),
        p05=float(np.quantile(per_hour, 0.05)),
        p95=float(np.quantile(per_hour, 0.95)),
        positive_resamples=float((per_hour > 0).mean()),
    )


def bootstrap(days, span, size, seed):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, days, (size, (days + span - 1) // span, 1))
    return ((starts + np.arange(span)) % days).reshape(size, -1)[:, :days]


def breakdown(folder, name, period, group):
    key = "ridge_squeeze_" + ("mix" if name == "ridge-mix" else "all") if name.startswith("ridge") else group
    metrics = json.loads((folder / f"{period}.json").read_text())[key]
    data = metrics["standard"]
    return dict(
        year=period[1:] if period != "Y2026" else "2026 至 12 月 24 日",
        hours=data["hours"],
        net=data["net"],
        rate=data["usdt_per_hour"],
        drawdown=data["max_dd_pct"],
        stress=metrics["stress"]["usdt_per_hour"],
        later=metrics["later"]["usdt_per_hour"],
    )


def export(root, output, principal, block, samples, seed):
    accounts = {
        "rate": (root / "checked/rate-20", "neutral_fixed"),
        "rate-short": (root / "checked/rate-short", "short"),
        "ridge-short": (root / "guard/oct/ridge-short", None),
        "ridge-mix": (root / "guard/oct/ridge-mix", None),
    }
    start = None
    ledgers = {}
    comparisons = []
    for name, (folder, group) in accounts.items():
        execution = json.loads((folder / "depth.json").read_text())
        model = (
            root / "checked/release" / name / "model.json"
            if name.startswith("ridge")
            else folder / "model.json"
        )
        version = hashlib.sha256(model.read_bytes()).hexdigest()
        annual = [breakdown(root / "guard", name, period, group) for period in ("Y2024", "Y2025", "Y2026")]
        if not name.startswith("ridge"):
            prior = json.loads((root / "checked/train-20/year-corrected-2023.json").read_text())
            old = prior["short_leader" if name == "rate-short" else "both_leader"]
            data = old["standard"]
            annual.insert(
                0,
                dict(
                    year=2023,
                    hours=data["hours"],
                    net=data["net"],
                    rate=data["usdt_per_hour"],
                    stress=old["stress"]["usdt_per_hour"],
                    later=old["later"]["usdt_per_hour"],
                    drawdown=data["max_dd_pct"],
                ),
            )
        for lag in (0, 60, 180):
            stamp, series = realized_path(folder, lag, principal)
            if start is None:
                start = stamp
                indices = bootstrap(len(series) // 24, block, samples, seed)
            if stamp != start:
                raise ValueError("各组起点不同")
            row = sensitivity(series, start, indices)
            metric = execution[str(lag)]
            comparisons.append(
                [
                    name,
                    lag,
                    utc(start),
                    utc(start + len(series) * 3600),
                    principal,
                    len(series),
                    metric["book_count"],
                    metric["tape_count"],
                    metric["trades"] - metric["matched"],
                    metric["net"],
                    metric["usdt_per_hour"],
                    metric["max_dd_pct"],
                    metric["cost"],
                    metric["funding"],
                    row["best_day"],
                    row["best_net"],
                    row["ex_day"],
                    row["ex_three"],
                    row["p05"],
                    row["p95"],
                ]
            )
            if lag == 0:
                ledgers[name] = series
                central = row
        report = dict(model=version, prior=annual, depth=execution, concentration=central)
        if name.startswith("ridge"):
            latest = json.loads((folder / "phase.json").read_text())
            report["phase"] = dict(
                count=latest["period"],
                median=latest["median"],
                worst=latest["min"],
                best=latest["max"],
                positive=sum(r["usdt_per_hour"] > 0 for r in latest["all"]),
            )
        destination = output / name
        destination.mkdir(parents=True, exist_ok=True)
        atomic_json(destination / "audit.json", report)
        print(
            name,
            round(execution["0"]["usdt_per_hour"], 4),
            {k: round(v, 4) if isinstance(v, float) else v for k, v in central.items()},
        )
    write_csv(
        output / "compared.csv",
        [
            "模拟账户",
            "延迟秒",
            "起始 UTC",
            "结束 UTC（不含）",
            "本金",
            "小时数",
            "盘口笔数",
            "聚合成交笔数",
            "加价估计笔数",
            "净收益 USDT",
            "每小时净收益 USDT",
            "最大回撤 %",
            "交易成本",
            "资金费净支出",
            "最佳日 UTC",
            "最佳日净收益",
            "最佳日按零计每小时",
            "最佳三日按零计每小时",
            f"{block}日分块重采样第5百分位",
            f"{block}日分块重采样第95百分位",
        ],
        comparisons,
    )
    series = zip(*ledgers.values(), strict=True)
    write_csv(
        output / "execution-hourly.csv",
        ["起点 UTC", "结束 UTC", *ledgers],
        [[utc(start + i * 3600), utc(start + (i + 1) * 3600), *values] for i, values in enumerate(series)],
    )
    pairs = {}
    for name in ("ridge-short", "ridge-mix"):
        for base in ("rate-short", "rate"):
            diff = ledgers[name] - ledgers[base]
            pairs[name + " / " + base] = dict(mean=float(diff.mean()), **sensitivity(diff, start, indices))
    atomic_json(output / "paired.json", dict(block=block, seed=seed, samples=samples, comparisons=pairs))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--capital", type=float, default=10000.0)
    cli.add_argument("--span", type=int, default=7)
    cli.add_argument("--samples", type=int, default=10000)
    cli.add_argument("--seed", type=int, default=9827)
    args = cli.parse_args()
    export(args.root, args.output, args.capital, args.span, args.samples, args.seed)


if __name__ == "__main__":
    main()
