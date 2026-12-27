from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from .basket import timestamp, utc
from .valuation_intervals import totals


def realized(ledger):
    values = ledger["hourly_net"]
    start = timestamp(ledger["first"])
    if len(values) != ledger["completed"] or sum(x is not None for x in values) != ledger["valid"]:
        raise ValueError("小时明细与核对结果不一致")
    if not math.isclose(sum(v or 0 for v in values), ledger["net_valid"], abs_tol=1e-6):
        raise ValueError("小时明细与累计金额不符")
    return {start + 3600 * i: x for i, x in enumerate(values)}


def aggregate(principal, values):
    if not values or any(v is None or not math.isfinite(v) for v in values):
        return None, None, None
    equity = peak = principal
    worst = 0
    for value in values:
        equity += value
        peak = max(peak, equity)
        worst = max(worst, (peak - equity) / peak)
    return round(sum(values), 6), round(sum(values) / len(values), 6), round(worst * 100, 4)


def tabulate(records, focus, principal):
    ledgers = {k: realized(v) for k, v in records.items()}
    common = set.intersection(*(set(ledgers[k]) for k in focus)) if focus else set()
    starts = sorted(common)
    rows = []
    for name, data in records.items():
        values = ledgers[name]
        cumulative = aggregate(principal, list(values.values()))
        shared = [values[t] for t in starts] if common.issubset(values) else []
        matched = aggregate(principal, shared)
        intervals = data.get("combined", [])
        if intervals:
            actual = list(values.values())
            cumulative = totals(actual, intervals, 0, len(actual), principal)
            if shared:
                offset = (starts[0] - timestamp(data["first"])) // 3600
                if not any(r["index"] + 1 in (offset, offset + len(shared)) for r in intervals):
                    matched = totals(actual, intervals, offset, len(shared), principal)
        rows.append(
            [
                name,
                data["first"],
                data["completed"],
                data["valid"],
                data["fills"],
                data["positions"],
                *cumulative,
                round(data["fees"], 6),
                round(data["funding"], 6),
                utc(starts[0]) if shared else "",
                len(shared),
                *matched,
                data["model"][:10],
            ]
        )
    sequence = []
    for t in sorted(set.union(*(set(s) for s in ledgers.values()))):
        sequence.append([utc(t), utc(t + 3600), *[s.get(t) for s in ledgers.values()]])
    return rows, sequence


def write(path, labels, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        table = csv.writer(f)
        table.writerow(labels)
        table.writerows(rows)
    tmp.replace(path)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--focus", nargs="+", required=True)
    args = cli.parse_args()
    result = json.loads(args.state.read_text())
    accounts = result["accounts"]
    principals = {row["capital"] for row in accounts.values()}
    if len(principals) != 1 or min(principals) <= 0:
        raise ValueError("各账户的起始本金不一致")
    rows, sequence = tabulate(accounts, args.focus, principals.pop())
    args.output.mkdir(exist_ok=True, parents=True)
    write(
        args.output / "summary.csv",
        [
            "模拟账户",
            "起点 UTC",
            "完整小时数",
            "有效小时数",
            "累计成交笔数",
            "持仓数",
            "已结算净收益 USDT",
            "每小时净收益 USDT",
            "最大回撤 %",
            "累计手续费 USDT",
            "资金费净支出 USDT",
            "对比起点 UTC",
            "共同小时数",
            "同期净收益 USDT",
            "同期每小时 USDT",
            "同期最大回撤 %",
            "模型版本",
        ],
        rows,
    )
    write(args.output / "hourly.csv", ["起点 UTC", "终点 UTC", *accounts], sequence)
    print(result["received"], "quotes", result["age"], "missing", result["missing"])
    for row in rows:
        print(row[0], row[2], row[3], row[4], "net", row[6], "hourly", row[7], "shared", row[12], row[14])


if __name__ == "__main__":
    main()
