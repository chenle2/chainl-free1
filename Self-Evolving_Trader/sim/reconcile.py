from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from microstructure.watch import atomic_json
from .basket import positive_streaks, utc
from .book_receipt import read as orderbook
from .paper import closing_books, executable
from .valuation_intervals import combined_periods


def check(value, reference, key):
    if not math.isclose(value, reference, abs_tol=1.0e-7, rel_tol=1.0e-10):
        raise ValueError(f"{key} 不一致 {value} {reference}")


def check_price(folder, boundary, order, held, allocation, scenario):
    receipt = orderbook(folder, boundary, order)
    symbol = order["symbol"]
    book = receipt["book"]
    rules = receipt["rules"]
    mid = (float(book["bids"][0][0]) + float(book["asks"][0][0])) / 2
    weight = allocation["weights"][symbol]
    check(order["target"], weight, "下单权重")
    base = scenario["notional"]
    if allocation.get("reinvest"):
        base = max(base, allocation["equity"])
    check(allocation["position_base"], base, "持仓计算基数")
    desired = round(math.floor(abs(weight) * base / mid / rules["step"]) * rules["step"], 12)
    if desired < rules["minimum"] or desired * mid < rules["notional"]:
        desired = 0.0
    target = math.copysign(desired, weight)
    check(target, held + order["quantity"], "目标持仓")
    amount = round(abs(order["quantity"]), 12)
    if amount < rules["minimum"] or (amount * mid < rules["notional"] and not order.get("reduce_only")):
        raise ValueError("成交数量或金额低于合约门槛")
    ratio = amount * mid / max(1.0, allocation["volume"][symbol] * 0.001)
    costs = scenario["costs"]
    adjusted = dict(costs, slippage=costs["slippage"] * (1 + math.sqrt(ratio)))
    check(executable(book, order["quantity"], adjusted), order["price"], "模拟成交价")


def check_signal_price(folder, boundary, order, held, forecast, scenario):
    receipt = orderbook(folder, boundary, order)
    rules = receipt["rules"]
    book = receipt["book"]
    symbol = order["symbol"]
    mid = (float(book["bids"][0][0]) + float(book["asks"][0][0])) / 2
    step = rules["step"]
    target = forecast["side"][symbol]
    if forecast["by_weight"]:
        target = forecast["allocation"]["weights"][symbol]
        amount = math.floor(abs(target) * scenario["notional"] / mid / step)
        quantity = round(amount * step, 12)
        if quantity < rules["minimum"] or quantity * mid < rules["notional"]:
            quantity = 0.0
        desired = math.copysign(quantity, target)
    else:
        lots = math.floor(scenario["notional"] / mid / step)
        desired = round(lots * step * target, 12)
        if target and (abs(desired) < rules["minimum"] or abs(desired) * mid < rules["notional"]):
            raise ValueError("按方向下单的目标低于合约门槛")
        if target * held > 0 and (not forecast.get("trim") or abs(desired) >= abs(held)):
            raise ValueError("同向持仓不符合减仓条件")
    check(order["target"], target, "策略目标")
    check(held + order["quantity"], desired, "目标持仓")
    check(executable(book, order["quantity"], scenario["costs"]), order["price"], "模拟成交价")


def recompute(root, version):
    folder = root / version
    state = json.loads((folder / "paper.json").read_text())
    if hashlib.sha256((folder / "model.json").read_bytes()).hexdigest() != state["model"]:
        raise ValueError("模型编号不符")
    costs = state["scenario"]["costs"]
    names = list(state["positions"])
    frozen = json.loads((folder / "model.json").read_text())["spec"]["symbols"]
    if names != frozen or (
        not state.get("rate") and names != json.loads((root / "quotes.json").read_text())["fixed"]["perp"]
    ):
        raise ValueError("监控品种发生变化")
    trades = state["trades"]
    budgets = {s: 0.0 for s in names}
    units = {s: 0.0 for s in names}
    paid = {s: 0.0 for s in names}
    accrued = {s: 0.0 for s in names}
    marks = {s: 0.0 for s in names}
    funding = {x["time"]: x["amounts"] for x in state["charges"]}
    if len(funding) != len(state["charges"]):
        raise ValueError("资金费重复入账")
    forecasts = {f["boundary"]: f for f in state["forecasts"]}
    if len(forecasts) != len(state["forecasts"]):
        raise ValueError("发现重复决策")
    if any(f["issued"] > stamp or f["issued"] < f["input_end"] for stamp, f in forecasts.items()):
        raise ValueError("决策时间异常")
    current = state["first"]
    intervals = {s["start"]: s for s in state["hours"]}
    if len(intervals) != len(state["hours"]):
        raise ValueError("重复结算")
    series = []
    processed = 0
    checked_books = 0
    while current < state["next"]:
        end = current + 3600
        for s, v in funding.get(current, {}).items():
            budgets[s] -= v
            accrued[s] += v
        for row in trades:
            if not current * 1000 <= row["ts"] < end * 1000:
                continue
            s = row["symbol"]
            if current not in forecasts:
                raise ValueError("成交未关联决策")
            delay = row["ts"] - (current + forecasts[current].get("lag", 0)) * 1000
            if row.get("passive"):
                if row["ts"] < (current + 300) * 1000:
                    raise ValueError("止盈早于可执行时刻")
                rate = forecasts[current]["take_profit"]["maker_bps"]
            else:
                if not 0 <= delay <= 121000:
                    raise ValueError("下单超过时限")
                rate = costs["commission"]
            if "books_since" in state and current >= state["books_since"] and not row.get("passive"):
                if not row.get("book_sha256"):
                    raise ValueError("缺少主动成交盘口摘要")
                if state.get("rate"):
                    check_price(
                        folder, current, row, units[s], forecasts[current]["allocation"], state["scenario"]
                    )
                else:
                    check_signal_price(folder, current, row, units[s], forecasts[current], state["scenario"])
                checked_books += 1
            price = row["price"]
            delta = row["quantity"]
            fee = price * abs(delta) * rate / 10000
            check(fee, row["fee"], "手续费")
            budgets[s] -= price * delta + fee
            paid[s] += fee
            if row.get("reduce_only") and (units[s] * delta >= 0 or abs(delta) > abs(units[s]) + 1.0e-10):
                raise ValueError(f"{s} 只减仓委托增加敞口")
            units[s] += delta
            if abs(units[s]) < 1e-10:
                units[s] = 0.0
            processed += 1
        if current in intervals:
            event = intervals[current]
            books = closing_books(root, end)
            earned = []
            for s in names:
                qty = units[s]
                value = budgets[s]
                if qty:
                    if s not in books:
                        if not event["invalid"]:
                            raise ValueError("有效小时缺少深度")
                        marks[s] = None
                        continue
                    price = executable(books[s], -qty, costs)
                    value += qty * price - abs(qty) * price * costs["commission"] / 10000
                if not event["invalid"]:
                    if marks[s] is None:
                        raise ValueError("缺少前一期估值")
                    net = value - marks[s]
                    check(net, event["pnl"][s], s + " 小时累计收益")
                    earned.append(net)
                marks[s] = value
            series.append(earned or [float("nan")] * len(names))
        current = end
    if processed != len(trades):
        raise ValueError("成交记录未完整核对")
    for s, p in state["positions"].items():
        check(units[s], p["qty"], s + " 合约数量")
        check(paid[s], p["fees"], s + " 手续费")
        check(accrued[s], p["funding"], s + " 资金费")
        check(budgets[s], p["cash"], s + " 现金余额")
        check(budgets[s] + units[s] * p["entry"], p["realized"], s + " 已实现收益")
    values = np.array(series, dtype=float).reshape(-1, len(names))
    runs, peaks = positive_streaks(values, 5)
    if peaks.tolist() != [h["five"] for h in state["hours"]]:
        raise ValueError("连续盈利统计不一致")
    if runs.size and runs[-1].tolist() != [state["counts"][s] for s in names]:
        raise ValueError("当前连续盈利次数不一致")
    valid = np.isfinite(values).all(axis=1)
    wins = (values > 1e-9).sum(axis=1)
    total = np.nansum(values, axis=1)
    count = int(valid.sum())
    return dict(
        group=version,
        capital=state["capital"] if "capital" in state else state["scenario"]["notional"] * len(names),
        model=state["model"],
        first=utc(state["first"]),
        next=utc(state["next"]),
        balances_checked=len(names),
        fills=len(trades),
        checked_books=checked_books,
        pending=state["pending"] is not None,
        deferred=state["deferred"] is not None,
        active=state.get("active", False),
        valid=count,
        completed=len(series),
        invalid=state["invalid"],
        fees=sum(paid.values()),
        funding=sum(accrued.values()),
        net_valid=float(total.sum()),
        usdt_per_hour=float(total.mean()) if count == len(total) and count else None,
        positive_hours=int((total > 1e-9).sum()),
        five=int(peaks[-1]) if peaks.size else 0,
        peak=int(peaks.max(initial=0)),
        hits=int(np.sum(peaks >= 18)),
        best_streak=int(runs.max(initial=0)),
        last_net=float(total[-1]) if valid.size and valid[-1] else None,
        positive=int(wins[-1]) if wins.size and valid[-1] else None,
        hourly_positive=wins.tolist(),
        hourly_net=[float(v) if ok else None for v, ok in zip(total, valid)],
        combined=combined_periods(folder, state),
        streak=state["counts"],
        positions=sum(abs(qty) > 1.0e-10 for qty in units.values()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    live = json.loads((args.state / "quotes.json").read_text())
    now = time.time()
    out = dict(
        received=utc(now), age=round(now - live["asof_ms"] / 1000, 2), missing=live["missing"], accounts={}
    )
    print(out["received"], "age", out["age"], "missing", out["missing"], flush=True)
    for path in sorted(args.state.glob("*/paper.json")):
        key = path.parent.name
        row = recompute(args.state, key)
        out["accounts"][key] = row
        print(
            key,
            "fills",
            row["fills"],
            "valid",
            row["valid"],
            row["completed"],
            "last",
            row["positive"],
            round(row["last_net"] or 0, 3),
            "sum",
            round(row["net_valid"], 3),
            "per_hour",
            round(row["usdt_per_hour"], 4) if row["usdt_per_hour"] is not None else None,
            "invalid",
            row["invalid"],
            "deferred",
            row["deferred"],
            "pending",
            row["pending"],
            flush=True,
        )
    if args.output:
        atomic_json(args.output, out)


if __name__ == "__main__":
    main()
