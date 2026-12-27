from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import product
from math import fsum, isclose, isfinite
from pathlib import Path

from microstructure.watch import atomic_json


DELAYS = (0, 60, 180)
SAMPLES = set(product(range(6), DELAYS))
RETAIN = {
    "标准": "原规则",
    "保留一位": "持仓优先 1 名",
    "保留两位": "持仓优先 2 名",
    "保留三位": "持仓优先 3 名",
    "两轮评分": "两次评分复核",
    "偏移0.1": "持仓优先 0.1 个标准差",
    "偏移0.25": "持仓优先 0.25 个标准差",
}


def label(kind, row):
    if kind == "gap":
        if row[1] not in ("6", "12", "24"):
            raise ValueError("持仓多空比回放周期无效")
        return "持仓多空比", f"{row[1]} 小时调仓", "固定"
    if kind == "keep":
        return "持仓多空比 · 6 小时换仓", RETAIN[row[1]], "固定"
    if kind == "crowd":
        return "全体账户逆向 · 6 小时换仓", RETAIN[row[1]], "固定"
    name = row[0]
    base = name.removeprefix("confirm-")
    direct = base.removeprefix("relative-")
    if direct != "adaptive-6h-direction-first-selloff-momentum" or row[1] not in ("固定", "复投"):
        raise ValueError("回放模型或仓位规则异常")
    combo = "动量与相对收益调仓" if base.startswith("relative-") else "分批动量"
    return combo, "入选复核" if name.startswith("confirm-") else "原规则", row[1]


def number(raw):
    value = float(raw)
    if not isfinite(value):
        raise ValueError("成交统计缺少有效数值")
    return value


def read_case(kind, row):
    if len(row) != (20 if kind == "entry" else 16):
        raise ValueError("回放列数异常")
    phase, delay, timeout = map(int, row[2:5])
    hours = number(row[5])
    if (phase, delay) not in SAMPLES or hours != 2040 or timeout not in (300, 900):
        raise ValueError("起算、延迟或回放长度有误")
    if kind == "entry":
        estimated, rate, dd, total, cost, carry, filled, absent = map(number, row[6:14])
    else:
        if row[0] != "2026-10-01T00:00:00Z":
            raise ValueError("回放日期不一致")
        amount, total, filled, absent, cost, carry = map(number, row[6:12])
        dd, estimated, rate = map(number, row[13:16])
        if not isclose(amount / hours, estimated, abs_tol=1.0e-7):
            raise ValueError("成本模型与每小时收益不一致")
    if not isclose(total / hours, rate, abs_tol=1.0e-7):
        raise ValueError("成交回放与每小时收益不一致")
    if not (
        0 <= dd <= 100
        and filled > 0
        and 0 <= absent <= filled
        and absent.is_integer()
        and filled.is_integer()
    ):
        raise ValueError("成交数、缺失数或回撤异常")
    return (phase, delay), dict(
        estimate=estimated,
        rate=rate,
        dd=dd,
        cost=cost / hours,
        carry=carry / hours,
        fills=int(filled),
        missing=int(absent),
        limit=timeout,
    )


def read_sets(paths):
    records = defaultdict(dict)
    digests = {}
    for kind, file in paths.items():
        digests[kind] = hashlib.sha256(file.read_bytes()).hexdigest()
        with file.open(encoding="utf-8-sig") as stream:
            input_rows = csv.reader(stream)
            next(input_rows)
            for row in input_rows:
                column = label(kind, row)
                key, data = read_case(kind, row)
                if key in records[column]:
                    raise ValueError("重复的起算位置或延迟")
                records[column][key] = data
    count = 25 if "crowd" in paths else 18
    if len(records) != count or any(set(samples) != SAMPLES for samples in records.values()):
        raise ValueError("成交复核对照集不完整")
    direct = records["持仓多空比", "6 小时调仓", "固定"]
    control = records["持仓多空比 · 6 小时换仓", "原规则", "固定"]
    for key in SAMPLES:
        for field, number in direct[key].items():
            if not isclose(number, control[key][field], abs_tol=1.0e-7):
                raise ValueError("两种实现的同一对照结果不一致")
    return records, digests


def summarize(paths):
    records, signatures = read_sets(paths)
    rows = []
    for (family, rule, cap), samples in sorted(records.items()):

        def average(key, delay):
            return fsum(samples[phase, delay][key] for phase in range(6)) / 6

        if any(
            abs(avg["estimate"] - samples[phase, 0]["estimate"]) > 1.0e-7
            for (phase, _), avg in samples.items()
        ):
            raise ValueError("同一策略延迟对照的基准不一致")
        instant = [samples[phase, 0]["rate"] for phase in range(6)]
        rows.append(
            dict(
                family=family,
                rule=rule,
                cap=cap,
                estimate=average("estimate", 0),
                rate=average("rate", 0),
                minute=average("rate", 60),
                three=average("rate", 180),
                worst=min(instant),
                best=max(instant),
                positive=sum(v > 1.0e-9 for v in instant),
                fees=average("cost", 0),
                funding=average("carry", 0),
                drawdown=max(samples[phase, 0]["dd"] for phase in range(6)),
                fills=sum(v["fills"] for v in samples.values()),
                missing=sum(v["missing"] for v in samples.values()),
            )
        )
    return dict(
        hours=2040,
        first="2026-10-01",
        until="2026-12-25",
        starts=6,
        max_seconds=max(v["limit"] for rec in records.values() for v in rec.values()),
        cases=len(records) * len(SAMPLES),
        fills=sum(r["fills"] for r in rows),
        missing=sum(r["missing"] for r in rows),
        rows=rows,
        sources=signatures,
    )


def save(result, folder):
    if result["missing"]:
        raise ValueError("仍有未匹配的成交，不发布完整成交复核结果")
    fields = [
        "组合",
        "换仓规则",
        "仓位上限",
        "估算每小时",
        "整点每小时",
        "延后60秒每小时",
        "延后180秒每小时",
        "整点最低每小时",
        "整点最高每小时",
        "盈利起点",
        "每小时成本",
        "每小时资金费支出",
        "最差回撤 %",
        "累计成交笔数",
        "未匹配数",
    ]
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "execution-reviewed.csv").open("w", encoding="utf-8-sig", newline="") as file:
        table = csv.writer(file)
        table.writerow(fields)
        for row in result["rows"]:
            table.writerow(list(row.values()))
    atomic_json(folder / "execution-reviewed.json", result)


def main():
    parser = argparse.ArgumentParser()
    for case in ("gap", "keep", "entry"):
        parser.add_argument("--" + case, type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--crowd", type=Path)
    args = parser.parse_args()
    inputs = dict(gap=args.gap, keep=args.keep, entry=args.entry)
    if args.crowd:
        inputs["crowd"] = args.crowd
    report = summarize(inputs)
    print(report["cases"], report["fills"], report["missing"], report["max_seconds"])
    if args.output:
        save(report, args.output)


if __name__ == "__main__":
    main()
