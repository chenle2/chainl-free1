from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .net_rate import factors, targets, rate_summary
from .engine import ExecutionCosts
from .basket import timestamp, utc
from .rate_fit import month_edges, sample, simulate


def plans(frozen):
    leaders = [entry["rule"] for entry in frozen["leaders"]]
    groups = {"max_fit": [frozen["unconstrained"]["rule"]]}
    if leaders:
        groups.update(leader=leaders[:1], three=leaders[:3], five=leaders[:5])
    return groups


def evaluate(root, frozen, start, end, override=None):
    capital = frozen["capital"]
    plan = plans(frozen) if override is None else override
    lag = frozen["lag"]
    grouped = {}
    for left, right in month_edges(start, end):
        panel, idx = sample(root, frozen["universe"], left, right)
        feats = factors(panel.panel)
        for key, members in plan.items():
            for stagger in (False, True):
                weights, stride = targets(feats, idx, lag, members, stagger)
                name = key + ("-stagger" if stagger else "")
                for variant, execution, delay in [
                    ("standard", ExecutionCosts(4, 1, 5), lag),
                    ("stress", ExecutionCosts(10, 3, 5), lag),
                    ("later", ExecutionCosts(4, 1, 5), lag + 1),
                ]:
                    data = grouped.setdefault(name, {}).setdefault(
                        variant,
                        dict(
                            hourly=[],
                            fees=0.0,
                            funding=0.0,
                            turnover=0.0,
                            trades=0,
                            allocation_peak=0.0,
                            exposure=0.0,
                            monthly={},
                            settled=0.0,
                        ),
                    )
                    # 整体信号推迟一根，仍使用同一组预先固定的调仓时点。
                    aligned = weights if delay == lag else targets(feats, idx, delay, members, stagger)[0]
                    pnl, dd, charge, carry, orders, amount, peak, used = simulate(
                        panel,
                        aligned,
                        idx,
                        stride,
                        capital + data["settled"],
                        capital,
                        execution,
                        delay,
                        frozen["turn_floor"],
                    )
                    data["hourly"].extend(pnl.tolist())
                    data["fees"] += charge
                    data["funding"] += carry
                    data["turnover"] += amount
                    data["trades"] += orders
                    data["allocation_peak"] = max(data["allocation_peak"], peak)
                    data["exposure"] += used
                    data["monthly"][utc(left)[:7]] = float(pnl.sum())
                    data["settled"] += float(pnl.sum())
    for name, variants in grouped.items():
        for v, d in variants.items():
            d.update(rate_summary(d["hourly"], capital))
            d["average_exposure"] = d.pop("exposure") / capital / d["hours"]
            if not np.isclose(d["settled"], d["net"]) or d["allocation_peak"] > 1.00001:
                raise ValueError(f"{name} {v} 仓位或收益核对失败")
    return grouped


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    args = cli.parse_args()
    choices = json.loads((args.folder / "frozen.json").read_text())
    start = timestamp(choices["cutoff"])
    results = evaluate(args.state, choices, start, args.end)
    for name, variants in results.items():
        print(
            name,
            [
                (k, round(r["usdt_per_hour"], 4), round(r["max_dd_pct"], 2), r["trades"])
                for k, r in variants.items()
            ],
        )
    atomic_json(args.folder / "evaluation.json", dict(start=utc(start), end=utc(args.end), results=results))


if __name__ == "__main__":
    main()
