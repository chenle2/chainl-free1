from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from microstructure.watch import atomic_json
from .rate_audit import write_csv


MODELS = {
    "rate": ("动量多空", "rate-20-fixed"),
    "rate-short": ("偏度空头", "rate-short-fixed"),
    "ridge-short": ("岭回归空头", "ridge-short-fixed"),
    "ridge-mix": ("岭回归混合", "ridge-mix-fixed"),
    "growth-rate": ("动量多空，利润再投入", "rate-20-compound"),
    "growth-skew": ("偏度空头，利润再投入", "rate-short-compound"),
    "growth-short": ("岭回归空头，利润再投入", "ridge-short-compound"),
    "growth-mix": ("岭回归混合，利润再投入", "ridge-mix-compound"),
    "blend-momentum": ("多空与趋势组合，动量", "blend-momentum-compound"),
    "blend-volatility": ("多空与趋势组合，波动率", "blend-volatility-compound"),
    "staged-rebound": ("分批调仓，反弹限仓", "staged-rebound-compound"),
    "limit-momentum": ("动量，反弹限仓", "limit-momentum-compound"),
    "limit-volatility": ("波动率，反弹限仓", "limit-volatility-compound"),
    "limit-rebound": ("混合组合，反弹限仓", "limit-rebound-compound"),
    "selloff-momentum": ("动量，普跌减仓", "selloff-momentum-compound"),
    "selloff-volatility": ("波动率，普跌减仓", "selloff-volatility-compound"),
    "direction-blend-momentum": ("动量，方向预测", "direction-blend-momentum-compound"),
    "direction-blend-volatility": ("波动率，方向预测", "direction-blend-volatility-compound"),
    "direction-selloff-momentum": ("动量，普跌减仓优先", "direction-selloff-momentum-compound"),
    "direction-selloff-volatility": ("波动率，普跌减仓优先", "direction-selloff-volatility-compound"),
    "direction-first-selloff-momentum": ("动量，方向预测优先", "direction-first-selloff-momentum-compound"),
    "direction-first-selloff-volatility": ("波动率，方向预测优先", "direction-first-selloff-volatility-compound"),
    "cycle-staged": ("分批调仓，偏度", "cycle-staged-compound"),
    "cycle-momentum": ("分批调仓，偏度与动量", "cycle-momentum-compound"),
    "cycle-volatility": ("分批调仓，偏度与波动率", "cycle-volatility-compound"),
    "cycle-guard": ("趋势切换，跌幅限仓", "cycle-guard-compound"),
    "rebound-guard": ("混合组合，跌幅限仓", "rebound-guard-compound"),
    "equal-long": ("等权多头", ""),
    "equal-short": ("等权空头", ""),
}


def read(path):
    return json.loads(path.read_text())


def execution_rows(variants):
    data = {}
    for offset, m in variants.items():
        count = m["matched"]
        book = count.get("book", 0)
        extra = count.get("extended", 0)
        tape = count.get("tape", 0) + extra
        known = book + tape
        if known + count.get("expired", 0) + count.get("estimated", 0) != m["fills"]:
            raise ValueError("交易样本的数量不一致")
        data[offset] = dict(
            book_count=book,
            tape_count=tape,
            extended=extra,
            matched=known,
            trades=m["fills"],
            missing=m["missing"],
            cost=m["fees"],
            net=m["net"],
            max_dd_pct=m["max_dd_pct"],
            usdt_per_hour=m["usdt_per_hour"],
            hours=m["hours"],
            nominal=m["average_nominal"],
        )
    return data


def scenario(v):
    return dict(v, net_pct=v["return_pct"], daily_positive=v["positive_days"], drawdown_pct=v["max_dd_pct"])


def timeline(profiles, name, data, location):
    history = []
    for period in ("2022", "2023", "2024", "2025", "2026", "validation", "full", "latest"):
        archive = read(profiles / period / (name + ".json"))
        if archive["model"] != data["model"]:
            raise ValueError("历史复核与模拟模型不一致")
        stats = archive["metrics"]
        normal = stats["0"]
        details = archive["summary"]
        data["samples"].append(
            [
                MODELS[name][0],
                name,
                normal["first_utc"],
                normal["end_utc"],
                normal["hours"],
                round(normal["usdt_per_hour"], 6),
                round(stats["stress"]["usdt_per_hour"], 6),
                round(stats["later"]["usdt_per_hour"], 6),
                round(normal["max_dd_pct"], 3),
                details["count"],
                details["positive"],
                round(details["median"], 6),
                round(details["worst"], 6),
                round(details["best"], 6),
                round(details["drawdown"], 3),
                details["failures"],
                round(max(r["peak"] for r in stats.values()) * 100, 4),
            ]
        )
        if period == "latest":
            for key, target in (("0", "test"), ("stress", "stress"), ("later", "later")):
                atomic_json(location / (target + ".json"), scenario(stats[key]))
            data["phase"] = details
        if period == "full":
            data["complete"] = details
        if period.isnumeric():
            history.append(
                dict(
                    year=period if period != "2026" else "2026 至 12 月 24 日",
                    hours=normal["hours"],
                    net=normal["net"],
                    rate=normal["usdt_per_hour"],
                    stress=stats["stress"]["usdt_per_hour"],
                    later=stats["later"]["usdt_per_hour"],
                    drawdown=normal["max_dd_pct"],
                    failures=details["failures"],
                    count=details["count"],
                )
            )
    return history


def window_data(folders, name, digest):
    selected = [f for f in folders if read(f / "versions.json").get(name) == digest]
    if not folders:
        return None
    if len(selected) != 1:
        raise ValueError(f"{name} 没有唯一对应的滚动评估结果")
    source = selected[0]
    with (source / "starts.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["模拟账户"] == name]
    with (source / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        stats = [r for r in csv.DictReader(stream) if r["模拟账户"] == name]
    windows = []
    for row in stats:
        duration = row["完整月数"]
        months = [p for p in rows if p["完整月数"] == duration]
        unique = {r["起始 UTC"] for r in months}
        count = int(row["启动月份数"])
        if count < 1 or count != len(months) or count != len(unique):
            raise ValueError("滚动评估的启动月份重复或缺失")
        windows.append(
            dict(
                months=int(duration),
                count=count,
                positive=int(row["盈利起点数"]),
                weighted=float(row["按时长加权每小时净收益 USDT"]),
                median=float(row["每小时净收益中位数"]),
                lower=float(row["每小时净收益第10百分位"]),
                stress=float(row["提高成本每小时中位数"]),
                drawdown=float(row["最差最大回撤 %"]),
            )
        )
    if not windows or len({r["months"] for r in windows}) != len(windows):
        raise ValueError("滚动评估期限重复或缺失")
    return dict(
        start=min(r["起始 UTC"] for r in rows)[:10],
        end=max(r["截至 UTC（不含）"] for r in rows)[:10],
        periods=sorted(windows, key=lambda s: s["months"]),
    )


def package(folder, version, destination, models, windows, groups):
    forecasts = folder / "historical"
    executed = read(folder / "execution" / version / "summary.json")
    without_asset = read(folder / "execution/skip-EVAA/summary.json")
    without_day = read(folder / "execution/skip-Dec04/summary.json")
    rows = []
    snapshot = []
    for name in groups:
        label, strategy = MODELS[name]
        location = destination / name
        location.mkdir(exist_ok=True, parents=True)
        model = (models / name / "model.json").read_bytes()
        meta = dict(model=hashlib.sha256(model).hexdigest(), samples=rows)
        history = timeline(forecasts, name, meta, location)
        if not strategy:
            continue
        prices = executed[strategy]
        main = prices["0"]
        depth = execution_rows(prices)
        if main["hours"] != 2040 or not all(case["hours"] == main["hours"] for case in prices.values()):
            raise ValueError("成交复核区间与历史区间不一致")
        concentration = dict(
            best_day=main["best_date"],
            best_net=main["best_net"],
            ex_day=main["excluding_best"],
            ex_three=main["excluding_three"],
        )
        audit = dict(
            model=meta["model"],
            depth=depth,
            concentration=concentration,
            feedback=True,
            extended=any(r["extended"] for r in depth.values()),
            prior=history,
            phase=meta["phase"],
            complete=meta["complete"],
            previous_nav=True,
            windows=window_data(windows, name, meta["model"]),
        )
        if strategy in without_asset and strategy in without_day:
            audit["stress_check"] = dict(
                date="2026-12-04",
                gross=main["average_nominal"],
                reinvest=main["reinvest"],
                skip_day=without_day[strategy]["0"]["usdt_per_hour"],
                skip_symbol=without_asset[strategy]["0"]["usdt_per_hour"],
            )
        atomic_json(location / "audit.json", audit)
        controls = audit.get("stress_check", {})
        snapshot.append(
            [
                label,
                name,
                json.loads(model)["capital"],
                main["hours"],
                round(main["net"], 2),
                round(main["usdt_per_hour"], 5),
                round(main["max_dd_pct"], 3),
                round(main["average_nominal"], 2),
                round(main["fees"], 2),
                round(main["funding"], 2),
                main["positive_days"],
                main["fills"],
                depth["0"]["book_count"],
                depth["0"]["tape_count"],
                depth["0"]["extended"],
                round(main["missing"], 2),
                round(depth["60"]["usdt_per_hour"], 5),
                round(depth["180"]["usdt_per_hour"], 5),
                main["best_date"],
                round(main["best_net"], 2),
                round(main["excluding_best"], 5),
                round(main["excluding_three"], 5),
                round(controls["skip_day"], 5) if controls else None,
                round(controls["skip_symbol"], 5) if controls else None,
            ]
        )
    write_csv(
        destination / "history.csv",
        [
            "策略",
            "账户",
            "起始 UTC",
            "截至 UTC（不含）",
            "自然小时",
            "月初启动每小时净收益 USDT",
            "提高成本每小时",
            "信号再延迟一小时每小时",
            "月初启动最大回撤 %",
            "启动时间数",
            "盈利时间数",
            "每小时净收益中位数",
            "每小时净收益最低值",
            "每小时净收益最高值",
            "最差最大回撤 %",
            "净值耗尽时间数",
            "最大调仓持仓额占净值 %",
        ],
        rows,
    )
    write_csv(
        destination / "execution.csv",
        [
            "策略",
            "账户",
            "初始本金 USDT",
            "自然小时",
            "净收益 USDT",
            "每小时净收益 USDT",
            "最大回撤 %",
            "平均持仓金额 USDT",
            "交易成本 USDT",
            "资金费净支出 USDT",
            "盈利天数",
            "成交笔数",
            "盘口笔数",
            "聚合成交笔数",
            "其中超过30秒的笔数",
            "未匹配名义金额 USDT",
            "延迟60秒每小时",
            "延迟180秒每小时",
            "最佳日 UTC",
            "最佳日净收益 USDT",
            "最佳日按零计每小时",
            "最佳三日按零计每小时",
            "12月4日全天空仓重新回放每小时",
            "EVAA空仓重新回放每小时",
        ],
        sorted(snapshot, key=lambda r: -r[5]),
    )
    for row in snapshot:
        print(row[1], row[5], row[6], row[15])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--prices", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--windows", type=Path, nargs="+", default=[])
    cli.add_argument("--groups", nargs="+", choices=list(MODELS))
    args = cli.parse_args()
    groups = args.groups or [k for k in MODELS if (args.models / k / "model.json").is_file()]
    if not groups or len(groups) != len(set(groups)):
        cli.error("模拟账户为空或存在重复")
    package(args.folder, args.prices, args.output, args.models, args.windows, groups)


if __name__ == "__main__":
    main()
