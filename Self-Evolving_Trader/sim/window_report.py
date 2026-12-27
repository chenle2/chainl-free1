from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path

from .basket import timestamp

CST = timezone(timedelta(hours=8))
TOLERANCE = 1e-9


def verify(data, start):
    audit = data["simulation"]
    selected = next(v for v in data["checks"] if timestamp(v["start"]) == start)
    if selected["incomplete"]:
        raise ValueError("窗口中存在无法核对的订单或估值")
    names = audit["symbols"]
    records = audit["records"]
    first = next(i for i, row in enumerate(records) if timestamp(row["time"]) == start)
    if not first or first + 5 > len(records):
        raise ValueError("缺少初始估值或后续行情")
    values = []
    trades = []
    for i, name in enumerate(names):
        previous = records[first - 1]["transactions"][i]
        row = []
        for k in range(5):
            bar = records[first + k]
            trade = bar["transactions"][i]
            if trade["symbol"] != name or timestamp(bar["time"]) != start + k * 3600:
                raise ValueError("交易顺序异常")
            if not math.isclose(trade["begin_qty"], previous["end_qty"], abs_tol=1e-8):
                raise ValueError("持仓不连续")
            fills = [x for x in (trade["entry"], trade["exit"]) if x]
            paid = sum(f["fee"] for f in fills)
            delta = sum(f["quantity"] * f["price"] for f in fills)
            amount = trade["mark"] - previous["mark"] - delta - paid - trade["funding"]
            if not math.isclose(amount, trade["net"], abs_tol=1e-8):
                raise ValueError(f"{name} 余额不一致")
            if not math.isclose(
                trade["end_qty"], trade["begin_qty"] + sum(f["quantity"] for f in fills), abs_tol=1e-8
            ):
                raise ValueError("持仓数量异常")
            for f in fills:
                if not (start + k * 3600) * 1000 <= f["ms"] < (start + (k + 1) * 3600) * 1000:
                    raise ValueError("成交超出小时窗口")
            row.append(amount)
            trades.append(
                [
                    name,
                    bar["time"],
                    trade["begin_qty"],
                    trade["end_qty"],
                    previous["mark"],
                    trade["mark"],
                    delta,
                    paid,
                    trade["funding"],
                    amount,
                ]
            )
            previous = trade
        values.append([name, *row, sum(row), all(v > TOLERANCE for v in row)])
    if sum(v[-1] for v in values) != selected["confirmed"] or not math.isclose(
        sum(v[-2] for v in values), selected["net"], abs_tol=1e-7
    ):
        raise ValueError("汇总不一致")
    return values, trades


def write(path, start, rows, trades):
    hours = [datetime.fromtimestamp(start + 3600 * k, CST).strftime("%m-%d %H:00") for k in range(5)]
    with path.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["合约（北京时间，净收益单位 USDT）", *hours, "累计净收益", "连续五小时盈利"])
        for name, *values in rows:
            writer.writerow([name, *[round(v, 6) for v in values[:-1]], "是" if values[-1] else "否"])
        writer.writerow(
            ["合计", *[round(sum(row[j] for row in rows), 6) for j in range(1, 7)], sum(v[-1] for v in rows)]
        )
    with path.with_name(path.name + "-ledger.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "合约",
                "窗口起点 UTC",
                "期初数量",
                "期末数量",
                "期初持仓估值",
                "期末持仓估值",
                "净买入金额",
                "手续费",
                "资金费净支出",
                "小时净收益",
            ]
        )
        for name, stamp, *values in sorted(trades, key=lambda r: (r[1], r[0])):
            writer.writerow([name, stamp, *[round(v, 10) for v in values]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--start", required=True, type=timestamp)
    parser.add_argument("--prefix", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.audit.read_text())
    for case in ("standard_book", "stress_book"):
        rows, trades = verify(data[case], args.start)
        print(case, sum(r[-1] for r in rows), sum(r[-2] for r in rows))
        write(args.prefix.with_name(args.prefix.name + "-" + case), args.start, rows, trades)


if __name__ == "__main__":
    main()
