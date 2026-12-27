from __future__ import annotations

import argparse
import math
from pathlib import Path

from sim.attribution import compare
from sim.basket import utc
from sim.group_ledger import read
from sim.live_table import write
from sim.reconcile import recompute
from sim.valuation_intervals import combined_periods, daily_records, intervals, marked_cash, totals

ROOT = Path("evaluations/live")


def window(tag, hours):
    folder = ROOT / "evidence" / tag
    names = sorted(p.parent.name for p in folder.glob("*/paper.json"))
    assert len(names) == 24
    stops = set(read(folder / n / "paper.json")["hours"][-1]["end"] for n in names)
    assert len(stops) == 1
    stop = next(iter(stops))
    first = stop - 3600 * hours
    costs, _ = compare(folder, names, first, stop)
    notes = []
    for name, *report in costs:
        book = read(folder / name / "paper.json")
        assert book["first"] <= first
        marks = intervals(folder / name, book, first, stop)
        assert sum(r["end"] - r["start"] for r in marks) == hours * 3600
        actual = math.fsum(math.fsum(v["pnl"].values()) for v in marks)
        begin, _ = marked_cash(folder, book, first)
        end, _ = marked_cash(folder, book, stop)
        cash = math.fsum(end.values()) - math.fsum(begin.values())
        assert abs(cash - actual) < 1.0e-7 and abs(cash - report[11]) < 1.0e-7
        audit = recompute(folder, name)
        merged = combined_periods(folder / name, book)
        amount, rate, risk = totals(
            audit["hourly_net"], merged, (first - book["first"]) // 3600, hours, audit["capital"]
        )
        assert abs(amount - actual) < 1.0e-6 and abs(rate - report[12]) < 1.0e-6
        coupled = [entry for entry in marks if entry.get("combined")]
        if stop % 86400 == 0 and hours == 24:
            day = next(d for d in daily_records(book, merged) if d["end"] == stop)
            assert abs(actual - day["pnl"]) < 1e-7
            for symbol in begin:
                assert abs(day["by_symbol"][symbol] - end[symbol] + begin[symbol]) < 1.0e-7
        incidents = book.get("valuation_sources", {})
        skipped = sum(v["missed_rebalance"] for k, v in incidents.items() if first <= int(k) < stop)
        notes.append(
            [
                name,
                utc(first),
                utc(stop),
                hours,
                actual,
                actual / hours,
                risk,
                report[3],
                report[8],
                report[9],
                report[10],
                hours - 2 * len(coupled),
                len(coupled),
                sum(math.fsum(d["pnl"].values()) for d in coupled),
                skipped,
                actual - cash,
            ]
        )
    out = ROOT / "daily-audits"
    out.mkdir(exist_ok=True)
    write(
        out / f"{tag}-{hours}.csv",
        [
            "账户",
            "开始 UTC",
            "截止 UTC",
            "自然小时",
            "净收益 USDT",
            "每小时净收益",
            "按有效端点计算最大回撤 %",
            "成交笔数",
            "手续费",
            "资金费净支出",
            "预计平仓成本变化",
            "直接观测小时",
            "两小时合计段数",
            "合计段损益",
            "跳过调仓次数",
            "与独立净值差值的误差",
        ],
        notes,
    )
    print(
        "window",
        utc(first),
        utc(stop),
        hours,
        len(notes),
        sum(r[4] > 0 for r in notes),
        sum(r[12] for r in notes),
        sum(r[14] for r in notes),
        max(abs(r[15]) for r in notes),
    )
    for r in notes[:4]:
        print(r[0], *[round(r[j], 5) for j in (4, 5, 6)])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("hours", type=int)
    args = cli.parse_args()
    window(args.tag, args.hours)
