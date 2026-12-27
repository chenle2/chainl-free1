from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from microstructure.watch import atomic_json
from .forward_report import CONTROL, LABELS, CANDIDATES
from .group_ledger import read
from .regime_observation import digest


CYCLES = {"positions-12h": 12, "positions-24h": 24, "rate": 48}
BOTH = {CONTROL, *CANDIDATES, "cycle-momentum"}
TIERS = {"regular": 3, "pressure": 2}
HOURS = {2023: 8760, 2024: 8784, 2025: 8760, 2026: 8592}
INTERVALS = {
    "四年": (2023, 2024, 2025, 2026),
    "前三年": (2023, 2024, 2025),
    "剔除LAB并递补": (2023, 2024, 2025, 2026),
}
MEASURES = {
    "rate": "每小时",
    "draw": "平均回撤",
    "tail": "最差回撤",
    "day": "最差日",
    "hour": "最差小时",
    "cost": "成本每小时",
    "funding": "资金费每小时",
    "exposure": "平均持仓",
    "turnover": "调仓每小时",
    "without_top": "扣当年第一合约",
    "without_days": "扣年度最佳三天",
}


def configurations(trial):
    spec = read(trial / "trial.json")
    if set(spec["versions"]) != set(LABELS) or spec["capital"] != 10000:
        raise ValueError("策略名单或初始本金不符")
    result = {}
    for key, code in spec["versions"].items():
        file = trial / key / "model.json"
        if digest(file) != code:
            raise ValueError("策略模板摘要不符")
        model = read(file)
        period = model["spec"]["members"][0]["stride"]
        compound = bool(model.get("reinvest"))
        if period != CYCLES.get(key, 6) or compound != (key in BOTH or key == "growth-short"):
            raise ValueError("调仓间隔或复投规则与试验设计不符")
        result[key, compound] = True
        if key in BOTH:
            result[key, False] = False
    return result


def rows(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def values(row, universe):
    tier, key, flag = row["情景"], row["策略"], int(row["复投"])
    official = int(row["原配置"])
    if tier not in TIERS or flag not in (0, 1) or universe.get((key, flag)) != official:
        raise ValueError("策略、仓位或成交情景未登记")
    history = {field: float(row[label]) for field, label in MEASURES.items()}
    if not all(math.isfinite(x) for x in history.values()):
        raise ValueError("回放指标缺失或非有限值")
    if (
        not 0 <= history["draw"] <= history["tail"] <= 100
        or min(history["exposure"], history["turnover"]) < 0
    ):
        raise ValueError("回撤、持仓或调仓额超出范围")
    active = int(row["路径"])
    profitable = int(row["盈利路径"])
    months = int(row["盈利月"])
    if not 0 <= profitable <= active or months < 0:
        raise ValueError("盈利路径或月份数量有误")
    return dict(
        id=key,
        name=LABELS[key],
        invest=bool(flag),
        official=bool(official),
        tier=tier,
        hours=int(row["小时"]),
        count=active,
        positive=profitable,
        months=months,
        **history,
    )


def annual(folder, file, universe, complete):
    result = {}
    for row in rows(folder, file):
        record = values(row, universe)
        year, omit = int(row["年"]), int(row["剔除LAB"])
        if year not in HOURS or omit not in (0, 1) or (omit and year != 2026):
            raise ValueError("回放年度或替补范围不符")
        period = CYCLES.get(record["id"], 6) if complete else 6
        if (
            int(row["未完成"])
            or record["count"] != period * TIERS[record["tier"]]
            or record["hours"] != HOURS[year]
        ):
            raise ValueError("年度回放缺少起点、延迟或有效时段")
        low, high = float(row["最差起点"]), float(row["最佳起点"])
        if (
            not math.isfinite(low)
            or not math.isfinite(high)
            or not low <= record["rate"] <= high
            or record["months"] > 12
        ):
            raise ValueError("年度起点收益范围有误")
        symbol = row["最大贡献"]
        amount = float(row["合约贡献"])
        if not symbol.isalnum() or not symbol.endswith("USDT") or (omit and symbol == "LABUSDT"):
            raise ValueError("合约贡献与币池不符")
        if not math.isclose(record["rate"] - amount / record["hours"], record["without_top"], abs_tol=1.0e-7):
            raise ValueError("年度首要合约贡献与总额不符")
        index = (year, omit, record["tier"], record["id"], record["invest"])
        if index in result:
            raise ValueError("重复的年度配置")
        result[index] = dict(
            record, year=year, omit=bool(omit), low=low, high=high, leader=symbol, contribution=amount
        )
    if len(result) != len(universe) * len(TIERS) * (len(HOURS) + 1):
        raise ValueError("缺少年度策略对照")
    return result


def verify_total(record, parts):
    count = len(parts)
    hours = sum(a["hours"] for a in parts)
    total = {k: sum(a[k] for a in parts) for k in ("count", "positive", "months")}
    total["hours"] = hours
    total["positive_years"] = sum(a["rate"] > 0.0 for a in parts)
    if any(record[k] != v for k, v in total.items()):
        raise ValueError("汇总时长或盈利次数不符")
    expected = {
        "draw": sum(a["draw"] for a in parts) / count,
        "tail": max(a["tail"] for a in parts),
        "day": min(a["day"] for a in parts),
        "hour": min(a["hour"] for a in parts),
        "low": min(a["low"] for a in parts),
        "weakest": min(a["rate"] for a in parts),
    }
    for k in MEASURES.keys() - expected.keys():
        expected[k] = math.fsum(a[k] * a["hours"] for a in parts) / hours
    if any(not math.isclose(record[k], v, abs_tol=1.0e-7, rel_tol=1.0e-10) for k, v in expected.items()):
        raise ValueError("跨年对照与年度明细不符")


def combined(folder, file, universe, periods):
    result = {}
    for row in rows(folder, file):
        record = values(row, universe)
        interval = row["区间"]
        if interval not in INTERVALS:
            raise ValueError("汇总区间无效")
        key = record["tier"], record["id"], record["invest"]
        index = (interval, *key)
        if index in result:
            raise ValueError("重复的跨年配置")
        parts = [
            periods[(y, int(interval == "剔除LAB并递补" and y == 2026), *key)] for y in INTERVALS[interval]
        ]
        record.update(
            scope=interval,
            positive_years=int(row["盈利年"]),
            weakest=float(row["最弱年"]),
            low=float(row["最低路径"]),
        )
        verify_total(record, parts)
        result[index] = record
    if len(result) != len(universe) * len(TIERS) * len(INTERVALS):
        raise ValueError("缺少跨年策略对照")
    return list(result.values())


def analyze(folder, trial):
    metadata = read(folder / "summary.json")
    files = metadata["files"]
    required = {"common.csv", "comparison.csv", "full.csv", "cycle.csv"}
    if metadata["trial"] != digest(trial / "trial.json") or metadata["failed"] != 0:
        raise ValueError("源试验不同或存在未完成的路径")
    if not required <= files.keys() or not all(digest(folder / k) == files[k] for k in required):
        raise ValueError("历史比较文件缺失或摘要不同")
    universe = configurations(trial)
    result = {}
    for mode, yearly, total in (
        ("common", "common.csv", "comparison.csv"),
        ("full", "full.csv", "cycle.csv"),
    ):
        annual_rows = annual(folder, yearly, universe, mode == "full")
        result[mode] = dict(
            years=list(annual_rows.values()), total=combined(folder, total, universe, annual_rows)
        )
    return dict(
        through="2026-12-24",
        capital=10000,
        trial=metadata["trial"],
        evidence=digest(folder / "summary.json"),
        **result,
    )


def publish(source, trial, output):
    result = analyze(source, trial)
    atomic_json(output, result)
    identity = digest(output)
    atomic_json(output.with_suffix(".sha256.json"), dict(sha256=identity, trial=result["trial"]))
    return result, identity


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--trial", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cmd = cli.parse_args()
    output, identity = publish(cmd.source, cmd.trial, cmd.output)
    print(len(output["common"]["years"]), len(output["full"]["total"]), identity)


if __name__ == "__main__":
    main()
