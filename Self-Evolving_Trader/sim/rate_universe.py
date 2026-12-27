from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .engine import ExecutionCosts
from .net_rate import factors, signals, rate_summary
from .rate_fit import month_edges, sample, simulate


def measure(root, count, rule, start, end, capital):
    pnl = [[] for _ in range(rule["stride"] + 2)]
    monthly = {}
    for a, b in month_edges(start, end):
        view, first = sample(root, str(count), a, b)
        target = signals(factors(view.panel), rule)
        flat = np.full_like(target, -1 / count)
        for i, hourly in enumerate(pnl):
            if i == len(pnl) - 1:
                cost, offset, portfolio = ExecutionCosts(4.0, 1.0, 5.0), 0, flat
            elif i == len(pnl) - 2:
                cost, offset, portfolio = ExecutionCosts(10.0, 3.0, 5.0), 0, target
            else:
                cost, offset, portfolio = ExecutionCosts(4.0, 1.0, 5.0), i, target
            result = simulate(
                view, portfolio, first + offset, rule["stride"], capital + sum(hourly), capital, cost, 1, 0.005
            )
            hourly.extend([0.0] * offset)
            hourly.extend(result[0].tolist())
            if i == 0:
                monthly[utc(a)[:7]] = float(result[0].sum())
    base = rate_summary(pnl[0], capital)
    variants = np.array([np.mean(seq) for seq in pnl[:-2]])
    base.update(
        monthly=monthly,
        stress=float(np.mean(pnl[-2])),
        passive=float(np.mean(pnl[-1])),
        median=float(np.median(variants)),
        worst=float(variants.min()),
        best=float(variants.max()),
        phases=variants.tolist(),
        ex_month=(sum(pnl[0]) - max(monthly.values())) / len(pnl[0]),
    )
    return base


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    args = cli.parse_args()
    model = json.loads(args.model.read_text())
    rule = model["spec"]["members"][0]
    cutoff = timestamp(model["fit_end"])
    out = {}
    for count in (10, 12, 15, 18, 20, 22, 25, 27, 30):
        fit = measure(args.state, count, rule, timestamp("2026-01-01"), cutoff, model["capital"])
        test = measure(args.state, count, rule, cutoff, args.end, model["capital"])
        out[count] = dict(fit=fit, holdout=test)
        print(
            count,
            round(fit["usdt_per_hour"], 3),
            *[round(test[k], 3) for k in ("usdt_per_hour", "median", "worst", "stress", "passive", "max_dd_pct")],
            flush=True,
        )
    atomic_json(args.output, out)


if __name__ == "__main__":
    main()
