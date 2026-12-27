from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .adaptive import normalized
from .basket import timestamp, utc
from .engine import ExecutionCosts
from .net_rate import factors, weights
from .rate_fit import month_edges, sample
from .rotation_fit import evaluate_grid, save_month


def forecasts(root, period, panel, first):
    cfg = json.loads((root / "learning.json").read_text())
    table = {}
    for horizon in cfg["horizons"]:
        with np.load(root / f"{period}-{horizon}.npz", allow_pickle=False) as data:
            if not np.array_equal(data["time"], panel.time) or list(data["symbols"]) != list(panel.symbols):
                raise ValueError("预测时间或合约顺序不符")
            if int(data["prior"]) > panel.time[first - 3]:
                raise ValueError("训练样本与预测期重叠")
            for name in ("risk_ridge", "risk_tree", "relative_ridge", "relative_tree"):
                table[f"{name}_{horizon}"] = normalized(data[name])
    for label in ("risk", "relative", "ridge", "tree", "pooled"):
        table[label] = np.mean(
            [v for k, v in table.items() if k.count("_") == 2 and (label == "pooled" or label in k)], axis=0
        )
    baseline = factors(panel)
    for destination, source in (("trend", "momentum_carry"), ("skew", "skew")):
        origin = normalized(baseline[source, 672 if source == "skew" else 336])
        for name in ("risk", "relative", "ridge", "tree", "pooled"):
            table[f"{destination}+{name}"] = origin + table[name]
    return table


def grid(signals):
    for name, data in signals.items():
        for mode, k in [("both", 2), ("both", 4), ("short", 4), ("short", 8), ("long", 4)]:
            yield dict(prediction=name, mode=mode, k=k), weights(data, 1, mode, k)


def train(state, cache, output, start, stop):
    output.mkdir(exist_ok=True, parents=True)
    fixed = json.loads((cache / "learning.json").read_text())
    strides = [6, 12, 24, 48, 72, 168]
    registered = output / "rotation.json"
    for left, right in month_edges(start, stop):
        period = utc(left)[:7]
        market, first = sample(state[int(period[:4])], str(fixed["count"]), left, right)
        models = grid(forecasts(cache, period, market.panel, first))
        config = dict(
            start=left,
            end=right,
            capital=fixed["principal"],
            size=fixed["count"],
            lag=fixed["lag"],
            minimum=0.005,
            strides=strides,
            forecasts=str(cache),
        )
        rules, metric = evaluate_grid(
            market,
            first,
            config["capital"],
            ExecutionCosts(4.0, 1.0, 5.0),
            config["lag"],
            config["minimum"],
            strides,
            models,
        )
        if registered.is_file() and rules != json.loads(registered.read_text()):
            raise ValueError("学习模型编号发生变化")
        if not registered.is_file():
            atomic_json(registered, rules)
        save_month(output / f"{period}.npz", config, rules, metric)
        print(period, len(rules), flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--market", nargs=2, action="append", required=True)
    cli.add_argument("--forecasts", type=Path, required=True)
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    args = cli.parse_args()
    sources = {int(year): Path(state) for year, state in args.market}
    train(sources, args.forecasts, args.folder, args.start, args.end)


if __name__ == "__main__":
    main()
