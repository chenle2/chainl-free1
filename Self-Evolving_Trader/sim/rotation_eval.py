from __future__ import annotations

import argparse
from functools import reduce
import json
from math import gcd
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .engine import ExecutionCosts
from .net_rate import rate_summary
from .rate_fit import sample, simulate
from .rotation import basket_weights, collect, mix, split


def allocations(components, rules):
    sizes = {r["k"] for group in rules.values() for r in group}
    baskets = {n: basket_weights(components, n) for n in sizes}
    return {
        label: [
            (r["stride"], mix(baskets[r["k"]], split(components, r), r["buying"], r["selling"]))
            for r in members
        ]
        for label, members in rules.items()
    }


def targets(raw, first, lag, shape):
    weights = np.zeros(shape)
    if not raw:
        return weights, 1
    stride = reduce(gcd, (n for n, _ in raw))
    time = np.arange(len(weights))
    for period, allocation in raw:
        index = time - (time - first + 1 + lag) % period
        weights += allocation[index.clip(0)] / len(raw)
    if (
        not np.isfinite(weights).all()
        or np.max(np.sum(abs(weights), axis=1)) > 1.0000001
        or np.max(abs(weights)) > 0.2500001
    ):
        raise ValueError("组合持仓超出上限")
    return weights, stride


def record(result, trades, key, offset, n):
    pnl, dd, fees, funding, orders, turnover, peak, total = trades
    if not np.isfinite(pnl).all() or len(pnl) != n or peak > 1.00001 or dd > 1:
        raise ValueError("组合模拟异常")
    result["fees"] += fees
    result["funding"] += funding
    result["turnover"] += turnover
    result["peak"] = max(result["peak"], peak)
    result["orders"] += orders
    result["gross"] += total
    result["hourly"].extend([0.0] * offset)
    result["hourly"].extend(pnl.tolist())
    result["monthly"][key] = float(pnl.sum())
    result["capital"] += float(pnl.sum())


def empty(capital):
    return dict(
        capital=capital,
        hourly=[],
        fees=0.0,
        funding=0.0,
        orders=0,
        turnover=0.0,
        monthly={},
        peak=0.0,
        gross=0.0,
    )


def model_targets(panel, start, stamp, config, candidates):
    dynamic = {name: r for name, r in candidates.items() if r and "indicator" in r[0]}
    predicted = {name: r for name, r in candidates.items() if r and "prediction" in r[0]}
    guarded = {name: r for name, r in candidates.items() if r and "filter" in r[0]}
    asymmetric = {name: r for name, r in candidates.items() if r and "long_score" in r[0]}
    positioning = {name: r for name, r in candidates.items() if r and "feature" in r[0]}
    used = set(dynamic) | set(predicted) | set(guarded) | set(asymmetric) | set(positioning)
    normal = {name: r for name, r in candidates.items() if name not in used}
    arrays = allocations(collect(panel), normal) if normal else {}
    if positioning:
        from .position_signals import combined, load, select

        bases, indicators = combined(panel, load(Path(config["observations"]), panel))
        for name, group in positioning.items():
            arrays[name] = [(rule["stride"], select(bases, indicators, rule)) for rule in group]
    if dynamic:
        from .directional import allocate, evidence

        data = evidence(panel)
    if predicted or guarded or asymmetric:
        from .net_rate import weights
        from .predicted import forecasts

        scores = forecasts(Path(config["forecasts"]), stamp[:7], panel, start)
        for name, models in predicted.items():
            arrays[name] = [
                (r["stride"], weights(scores[r["prediction"]], 1, r["mode"], r["k"])) for r in models
            ]
    if asymmetric:
        from .cross_section import ranks, exposure

        measurements = ranks(panel, scores["risk_ridge_48"])
        for name, group in asymmetric.items():
            arrays[name] = [(rule["stride"], exposure(measurements, rule)) for rule in group]
    if guarded:
        from .ridge_signal import prepare, protected

        inputs = prepare(panel, scores)

    def target(name, first, lag):
        if name in dynamic:
            return allocate(data, dynamic[name], first, lag)
        if name in guarded:
            group = guarded[name]
            interval = reduce(gcd, [r["stride"] for r in group])
            positions = np.mean([protected(inputs, first, lag, rule) for rule in group], axis=0)
            return positions, interval
        return targets(arrays[name], first, lag, panel.close.shape)

    return target


def evaluate(plan, sources, runs, headline):
    config = plan["config"]
    initial = config["capital"]
    groups = {}
    previous = None
    first_time = None
    for stamp, step in sorted(plan["selection"].items()):
        left, right = timestamp(stamp), timestamp(step["end"])
        if first_time is None:
            first_time = left
        reverse = plan.get("period") == "prior"
        if reverse and right > timestamp(step["start"]):
            raise ValueError("历史复核时段覆盖训练数据")
        if not reverse and timestamp(step["cutoff"]) >= left:
            raise ValueError("训练期与评估期重叠")
        if previous is not None and previous != left:
            raise ValueError("结算时间不连续")
        previous = right
        view, start = sample(sources[int(stamp[:4])], str(config["size"]), left, right)
        if set(step["groups"]) & set(headline):
            raise ValueError("评估账户与基准重名")
        candidates = dict(step["groups"], **headline)
        resolve = model_targets(view.panel, start, stamp, config, candidates)
        for name in candidates:
            by_scenario = groups.setdefault(name, {})
            cache = {}
            for kind, costs, offset, lag in runs:
                result = by_scenario.setdefault(kind, empty(initial))
                first = start + offset
                if (first, lag) not in cache:
                    cache[first, lag] = resolve(name, first, lag)
                positions, stride = cache[first, lag]
                trades = simulate(
                    view, positions, first, stride, result["capital"], initial, costs, lag, config["minimum"]
                )
                record(result, trades, stamp[:7], offset, (right - left) // 3600 - offset)
    for label, scenarios in groups.items():
        for name, out in scenarios.items():
            out.update(rate_summary(out["hourly"], initial))
            if out["hours"] != (previous - first_time) // 3600 or not np.isclose(
                out["net"], out["capital"] - initial
            ):
                raise ValueError(f"{label} {name} 结算不一致")
            out.update(
                first_utc=utc(first_time),
                end_utc=utc(previous),
                average_exposure=out["gross"] / out["hours"] / initial,
            )
    return groups


def baselines():
    def rule(factor, k, period, regime):
        return [dict(buying=factor, selling=factor, k=k, stride=period, regime=regime, bias="balanced")]

    return dict(
        short=rule("skew", 4, 6, "short"),
        neutral_fixed=rule("momentum_carry", 2, 48, "neutral"),
        short_equal=rule("skew", 20, 6, "short"),
    )


def scenarios(lag):
    nominal = ExecutionCosts(4.0, 1.0, 5.0)
    return [
        ("standard", nominal, 0, lag),
        ("stress", ExecutionCosts(10.0, 3.0, 5.0), 0, lag),
        ("later", nominal, 0, lag + 1),
        ("offset", nominal, 5, lag),
    ]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--market", nargs=2, action="append", required=True)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    sources = {int(year): Path(folder) for year, folder in args.market}
    plan = json.loads(args.plan.read_text())
    results = evaluate(plan, sources, scenarios(plan["config"]["lag"]), baselines())
    atomic_json(args.output, results)
    for label, rows in results.items():
        print(
            label,
            *[round(s["usdt_per_hour"], 4) for s in rows.values()],
            round(rows["standard"]["max_dd_pct"], 2),
            round(rows["standard"]["average_exposure"], 3),
            flush=True,
        )


if __name__ == "__main__":
    main()
