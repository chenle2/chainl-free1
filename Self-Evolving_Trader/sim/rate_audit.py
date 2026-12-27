from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .liquid_panel import liquid_market
from .net_rate import factors, signals, rate_summary
from .rate_fit import month_edges


def estimate(amount, price, volume, tick, cost):
    extra = cost["slippage"] * (1 + np.sqrt(amount / np.maximum(1.0, 0.001 * volume)))
    return amount * (
        (cost["commission"] + extra) / 1.0e4 + np.maximum(tick / price, cost["spread"] / 1.0e4) / 2
    )


def trace(root, model, begin, end):
    spec = model["spec"]["members"]
    if model["spec"]["stagger"] or len(spec) != 1:
        raise ValueError("仅核对单个固定调仓策略")
    rule = spec[0]

    def strategy(panel, first):
        return signals(factors(panel), rule), rule["stride"]

    return trace_portfolio(root, model, begin, end, strategy, None)


def trace_portfolio(root, model, begin, end, strategy, breakdown):
    return trace_orders(root, model, begin, end, strategy, breakdown, None)


def trace_orders(root, model, begin, end, strategy, breakdown, reprice):
    def plan(view, first):
        return strategy(view.panel, first)

    return trace_market(root, model, begin, end, plan, breakdown, reprice)


def trace_market(root, model, begin, end, strategy, breakdown, reprice):
    return trace_offset(root, model, begin, end, strategy, breakdown, reprice, 0)


def trace_offset(root, model, begin, end, strategy, breakdown, reprice, phase):
    if type(phase) is not int or phase < 0:
        raise ValueError("月初推迟时间必须是非负整数小时")
    unit = model["capital"]
    cost = model["scenario"]["costs"]
    capital = unit
    rows = []
    trades = []
    contributions = {}
    for lo, hi in month_edges(begin, end):
        source = root[int(utc(lo)[:4])] if isinstance(root, dict) else root
        view = liquid_market(source, lo, hi, len(model["spec"]["symbols"]))
        p = view.panel
        before = 40 * 24
        if before + phase >= len(p.time):
            raise ValueError("首笔交易已超过月度评估区间")
        decisions, interval = strategy(view, before + phase)
        increments = np.broadcast_to(p.ticks, p.open.shape)
        previous = p.close[before - 1]
        held = np.zeros(len(p.symbols))
        reserve = np.zeros_like(held)
        for k, ts in enumerate(p.time[before:]):
            i = before + k
            op, close = p.open[i], p.close[i]
            tick = increments[i]
            cutoff = i - 1 - model["lag_hours"]
            volume = view.volume[cutoff]
            funding = held * p.funding[i]
            prior = held * (op - previous) + reserve - funding
            available = max(0.0, capital)
            limit = 0.98 * (available if model.get("reinvest") else min(available, unit))
            valid = view.live[i]
            q = held.copy()
            amounts = held * previous
            gross = np.sum(abs(amounts))
            scheduled = k >= phase and (k - phase) % interval == 0
            if scheduled or gross > available:
                w = decisions[cutoff] if scheduled else amounts / gross
                cap = np.minimum(volume * 0.0025, limit * 0.25)
                targets = np.clip(w * limit, -cap, cap)
                same = (amounts * targets > 0) & (abs(targets - amounts) < model["threshold"] * limit)
                targets[same] = amounts[same]
                targets[~valid] = 0.0
                scale = min(1.0, limit / max(1.0e-9, np.sum(abs(targets))))
                unchanged = (scale >= 1.0 - 1.0e-12) & (targets == amounts)
                targets *= scale
                q = np.sign(targets) * np.floor(abs(targets) / op / view.step + 1.0e-9) * view.step
                q[(abs(q) < view.minimum) | (abs(q) * op < view.min_amount)] = 0.0
                safe = abs(held) * op <= abs(targets) * (1 + min(model["threshold"], 0.01))
                q[unchanged & safe] = held[unchanged & safe]
            q[~valid] = 0.0
            diff = abs(q - held)
            increase = (q * held >= 0.0) & (abs(q) > abs(held))
            excluded = (diff < view.minimum - 1e-6 * view.step) | (increase & (diff * op < view.min_amount))
            q[excluded] = held[excluded]
            trade = (q - held) * op
            fee = estimate(abs(trade), op, volume, tick, cost) + abs(trade) * 0.002 * (~valid)
            reserve = estimate(abs(q) * close, close, volume, tick, cost)
            if reprice is not None:
                for j in np.flatnonzero(abs(trade) > 1.0e-7):
                    fee[j] = reprice(
                        int(ts),
                        p.symbols[j],
                        float(q[j] - held[j]),
                        float(op[j]),
                        float(volume[j]),
                        float(fee[j]),
                        bool(valid[j]),
                    )
                if i + 1 == len(p.time):
                    for j in np.flatnonzero(q):
                        reserve[j] = reprice(
                            int(hi - 1),
                            p.symbols[j],
                            float(-q[j]),
                            float(close[j]),
                            float(volume[j]),
                            float(reserve[j]),
                            True,
                        )
            net = prior + q * (close - op) - fee - reserve
            capital += net.sum()
            if breakdown is not None:
                adverse = np.where(q > 0, p.low[i], p.high[i])
                stress = capital + q @ (adverse - close)
                worst = float(abs(q) @ adverse)
                for j in np.flatnonzero((abs(q) + abs(held)) > 0):
                    breakdown.append(
                        [
                            utc(ts),
                            p.symbols[j],
                            q[j],
                            op[j],
                            close[j],
                            funding[j],
                            fee[j],
                            net[j],
                            q[j] * (adverse[j] - op[j]),
                            stress,
                            worst,
                            p.close[cutoff, j],
                            p.close[cutoff - 24, j],
                            p.close[cutoff - 168, j],
                            np.sum(
                                p.funding[cutoff - 23 : cutoff + 1, j] / p.open[cutoff - 23 : cutoff + 1, j]
                            ),
                        ]
                    )
            for j in np.flatnonzero(abs(trade) > 1.0e-7):
                trades.append(
                    [
                        utc(ts),
                        p.symbols[j],
                        float(q[j] - held[j]),
                        float(op[j]),
                        float(fee[j]),
                        float(volume[j]),
                        float(tick[j]),
                    ]
                )
            for s, v in zip(p.symbols, net):
                contributions[s] = contributions.get(s, 0.0) + float(v)
            rows.append(
                [
                    utc(ts),
                    float(net.sum()),
                    float(capital),
                    float(abs(q) @ close),
                    float(fee.sum()),
                    float(funding.sum()),
                    float(reserve.sum()),
                ]
            )
            held = q
            previous = close
        for j in np.flatnonzero(abs(held) > 0):
            trades.append(
                [
                    utc(hi - 1),
                    p.symbols[j],
                    float(-held[j]),
                    float(previous[j]),
                    float(reserve[j]),
                    float(volume[j]),
                    float(tick[j]),
                ]
            )
    return rows, trades, contributions


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(fields)
        table.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    args = parser.parse_args()
    model = json.loads(args.model.read_text())
    benchmark = json.loads(args.benchmark.read_text())
    begin = timestamp(benchmark["first_utc"])
    end = timestamp(benchmark["end_utc"])
    if timestamp(model["fit_end"]) > begin:
        parser.error("评估时段与拟合期重叠")
    rows, trades, contributions = trace(args.state, model, begin, end)
    measured = [x[1] for x in rows]
    np.testing.assert_allclose(measured, benchmark["hourly"], atol=1.0e-7)
    result = rate_summary(measured, model["capital"])
    result["contribution"] = contributions
    result["fees"] = sum(item[4] for item in trades)
    result["funding"] = sum(item[5] for item in rows)
    result["first_utc"] = utc(begin)
    result["end_utc"] = utc(end)
    result["monthly"] = benchmark["monthly"]
    args.output.mkdir(exist_ok=True, parents=True)
    atomic_json(args.output / "reconciled.json", result)
    write_csv(
        args.output / "hours.csv",
        [
            "小时起点 UTC",
            "净收益",
            "结算净值",
            "名义持仓金额",
            "本小时交易成本",
            "资金费净支出",
            "估计平仓成本",
        ],
        rows,
    )
    write_csv(
        args.output / "fills.csv",
        [
            "时间 UTC",
            "合约",
            "数量变化",
            "参考价",
            "估算交易成本",
            "过去 24 小时成交额中位数",
            "最小价格变动",
        ],
        trades,
    )
    print(
        "hours",
        len(rows),
        "orders",
        len(trades),
        "net per hour",
        result["usdt_per_hour"],
        "fees",
        result["fees"],
    )


if __name__ == "__main__":
    main()
