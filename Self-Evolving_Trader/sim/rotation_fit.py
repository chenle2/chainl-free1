from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .engine import ExecutionCosts
from .rate_fit import month_edges, sample, simulate
from .rotation import basket_weights, candidates, collect, exposure_grid, mix


def grid(components):
    for count in (2, 4, 8):
        orders = basket_weights(components, count)
        for policy, regime in exposure_grid(components):
            kind = policy["regime"]
            if count == 2 and kind != "neutral":
                continue
            for buying, selling in candidates():
                if kind in ("long", "short") and buying != selling:
                    continue
                portfolio = mix(orders, regime, buying, selling)
                spec = dict(buying=buying, selling=selling, k=count, **policy)
                yield spec, portfolio


def run_month(view, first, capital, execution, lag, limit, strides, family):
    if family == "directional":
        from .directional import evidence, grid as model_grid

        models = model_grid(evidence(view.panel), first, lag)
    else:
        models = grid(collect(view.panel))
    return evaluate_grid(view, first, capital, execution, lag, limit, strides, models)


def evaluate_grid(view, first, capital, execution, lag, limit, strides, models):
    records = []
    params = []
    for spec, weights in models:
        for stride in strides:
            pnl, dd, fees, funding, orders, turnover, peak, gross = simulate(
                view, weights, first, stride, capital, capital, execution, lag, limit
            )
            params.append(dict(stride=stride, **spec))
            records.append((pnl.sum(), dd, fees, funding, orders, turnover, peak, gross / len(pnl)))
    return params, np.asarray(records)


def save_month(path, config, rules, matrix):
    unique = hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()
    target = path.with_suffix(".tmp")
    with target.open("wb") as stream:
        np.savez_compressed(stream, rules=unique, config=json.dumps(config, sort_keys=True), results=matrix)
    target.replace(path)


def scan(folder, state, start, end, capital, count, family):
    folder.mkdir(exist_ok=True, parents=True)
    registry = folder / "rotation.json"
    schedule = [6] if family == "directional" else [6, 12, 24, 48, 72, 168]
    base = json.loads(registry.read_text()) if registry.is_file() else None
    for left, right in month_edges(start, end):
        period = utc(left)[:7]
        path = folder / f"{period}.npz"
        config = dict(
            start=left, end=right, capital=capital, size=count, lag=1, minimum=0.005, strides=schedule
        )
        if path.is_file() and base:
            with np.load(path, allow_pickle=False) as previous:
                if json.loads(str(previous["config"])) != config:
                    raise ValueError(f"{period} 已有不同配置")
            continue
        view, first = sample(state, str(count), left, right)
        rules, matrix = run_month(
            view,
            first,
            capital,
            ExecutionCosts(4.0, 1.0, 5.0),
            config["lag"],
            config["minimum"],
            schedule,
            family,
        )
        if base is None:
            base = rules
            atomic_json(registry, rules)
        if base != rules or not np.isfinite(matrix).all() or matrix[:, 6].max() > 1.00001:
            raise ValueError(f"{period} 规则集合、收益或资金占用异常")
        save_month(path, config, rules, matrix)
        print(period, len(rules), int((matrix[:, 0] > 0).sum()), flush=True)


def load_months(folder, start, end):
    rules = json.loads((folder / "rotation.json").read_text())
    expected = hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()
    data = []
    hours = []
    cfg = None
    for left, right in month_edges(start, end):
        path = folder / f"{utc(left)[:7]}.npz"
        with np.load(path, allow_pickle=False) as raw:
            stored = json.loads(str(raw["config"]))
            if str(raw["rules"]) != expected or stored.pop("start") != left or stored.pop("end") != right:
                raise ValueError("时间范围或参数编号不符")
            if cfg is not None and cfg != stored:
                raise ValueError("不同月份的执行规则不一致")
            cfg = stored
            data.append(raw["results"])
            hours.append((right - left) // 3600)
    return rules, np.asarray(data), np.asarray(hours), cfg


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--count", type=int, default=20)
    cli.add_argument("--capital", type=float, default=10000.0)
    cli.add_argument("--family", choices=["rotation", "directional"], default="rotation")
    args = cli.parse_args()
    scan(args.folder, args.state, args.start, args.end, args.capital, args.count, args.family)


if __name__ == "__main__":
    main()
