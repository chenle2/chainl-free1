from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from microstructure.depth_integrity import verified_slots
from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .net_rate import rate_summary
from .rate_audit import write_csv


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        next(rows)
        return list(rows)


def prices_for(archive, account):
    result = {}
    for entry in archive["verified"].values():
        for order in entry["orders"]:
            if order["account"] != account:
                continue
            key = order["time"], order["symbol"], order["delta"] > 0, order["reference"]
            if key in result:
                raise ValueError("存在重复的盘口记录")
            result[key] = verified_slots(order)
    return result


def check_sizes(trades, rules):
    current = defaultdict(float)
    reductions = 0
    for date, symbol, quantity, ref, *_ in trades:
        delta = float(quantity)
        ruleset = rules[symbol]
        old = current[symbol]
        step = ruleset["step"]
        if (
            abs(delta) < ruleset["minimum"] - step * 1e-6
            or abs(round(delta / step) * step - delta) > step * 1e-6
        ):
            raise ValueError(f"{date} {symbol} 数量或精度错误")
        new = round(old + delta, 12)
        if abs(delta) * float(ref) < ruleset["notional"]:
            if old * delta >= 0 or abs(delta) > abs(old) + step * 1e-6:
                raise ValueError(f"{date} {symbol} 增仓金额低于门槛")
            reductions += 1
        current[symbol] = new
    if any(abs(q) > rules[s]["step"] * 1e-6 for s, q in current.items()):
        raise ValueError("期末仍有未结清的持仓")
    return reductions


def execution_cost(delta, base, price, volume, slip, commission):
    amount = abs(delta) * base
    impact = slip * (1 + math.sqrt(amount / max(1.0, float(volume) * 0.001)))
    execution = price * (1 + math.copysign(impact / 10000, delta))
    return delta * (execution - base) + abs(delta) * execution * commission / 10000


def reprice(folder, slots, rules, lag, commission, slip, missing_bps):
    hours = load_rows(folder / "hours.csv")
    trades = load_rows(folder / "fills.csv")
    report = json.loads((folder / "reconciled.json").read_text())
    start = timestamp(report["first_utc"])
    series = np.array([float(r[1]) for r in hours])
    capital = float(hours[0][2]) - series[0]
    if any(timestamp(r[0]) != start + i * 3600 for i, r in enumerate(hours)):
        raise ValueError("小时记录不连续")
    if len(series) != report["hours"] or not math.isclose(series.sum(), report["net"], abs_tol=1e-6):
        raise ValueError("小时净收益与原始汇总不符")
    reductions = check_sizes(trades, rules)
    original = sum(float(r[4]) for r in trades)
    if not math.isclose(original, report["fees"], abs_tol=1e-6):
        raise ValueError("成交成本与原始汇总不符")
    total = verified = matched = charged = 0.0
    tape_count = 0
    tape_amount = 0.0
    records = []
    for date, symbol, quantity, ref, fee, volume, _ in trades:
        delta, base, estimated = float(quantity), float(ref), float(fee)
        stamp = timestamp(date)
        slot = slots.get((date, symbol, delta > 0, base), {}).get(str(lag))
        amount = abs(delta) * base
        total += amount
        cost = estimated + amount * missing_bps / 10000
        tape = bool(slot and slot.get("source") == "aggTrades")
        if slot:
            price = slot["px"]
            delay = slot["stamp"] - stamp
            closing = stamp % 3600 == 3599
            in_window = -45 <= delay <= 0 if closing else lag <= delay < lag + 31
            if (
                not in_window
                or slot["quantity"] < abs(delta)
                or (not tape and not 0 < slot["band"] <= 1.0)
                or (tape and not 0 < slot["fraction"] <= 1)
                or not price > 0
            ):
                raise ValueError(f"{date} {symbol} 的盘口时间、价格或容量不符合要求")
            cost = execution_cost(delta, base, price, volume, slip, commission)
            if tape:
                tape_count += 1
                tape_amount += amount
            matched += amount
            verified += 1
        index = (stamp - start) // 3600
        if not 0 <= index < len(hours):
            raise ValueError("订单时间越界")
        series[index] += estimated - cost
        charged += cost
        records.append(
            [
                date,
                symbol,
                delta,
                base,
                utc(slot["stamp"]) if slot else "",
                slot["px"] if slot else "",
                slot.get("band", "") if slot else "",
                ("聚合成交" if tape else "盘口") if slot else "缺失加价",
                estimated,
                cost,
            ]
        )
    metrics = rate_summary(series, capital)
    if not math.isclose(metrics["net"], report["net"] + original - charged, abs_tol=1e-6):
        raise ValueError("成本修正后账本不平")
    metrics.update(
        matched=int(verified),
        book_count=int(verified) - tape_count,
        book_pct=(matched - tape_amount) / total * 100,
        tape_count=tape_count,
        tape_pct=tape_amount / total * 100,
        trades=len(trades),
        matched_pct=matched / total * 100,
        missing=total - matched,
        subminimum_reductions=reductions,
        cost=charged,
        original=original,
        funding=report["funding"],
        commission_bps=commission,
        slippage_bps=slip,
        missing_bps=missing_bps,
    )
    return metrics, records


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--depth", type=Path, required=True)
    cli.add_argument("--accounts", nargs="+", type=Path, required=True)
    cli.add_argument("--commission", type=float, default=5.0)
    cli.add_argument("--slippage", type=float, default=1.0)
    cli.add_argument("--missing-bps", type=float, default=20.0)
    args = cli.parse_args()
    book = json.loads((args.depth / "depth-results.json").read_text())
    rules = json.loads((args.depth / "pool.json").read_text())["meta"]
    for folder in args.accounts:
        snapshots = prices_for(book, folder.name)
        extra = {k.stem: json.loads(k.read_text()) for k in (args.depth / "tape-check").glob("*.json")}
        for pair, values in prices_for({"verified": extra}, folder.name).items():
            snapshots[pair] = {**values, **snapshots.get(pair, {})}
        outputs = {}
        for lag in (0, 60, 180):
            metrics, records = reprice(
                folder,
                snapshots,
                rules,
                lag,
                args.commission,
                args.slippage,
                args.missing_bps,
            )
            outputs[lag] = metrics
            write_csv(
                folder / f"depth-{lag}.csv",
                [
                    "原时间 UTC",
                    "合约",
                    "数量变化",
                    "参考价",
                    "采样时间 UTC",
                    "样本均价",
                    "深度范围 %",
                    "数据来源",
                    "估算交易成本",
                    "修正交易成本",
                ],
                records,
            )
            print(
                folder.name,
                lag,
                metrics["matched"],
                metrics["trades"],
                metrics["matched_pct"],
                metrics["usdt_per_hour"],
                metrics["max_dd_pct"],
                metrics["subminimum_reductions"],
            )
        atomic_json(folder / "depth.json", outputs)


if __name__ == "__main__":
    main()
