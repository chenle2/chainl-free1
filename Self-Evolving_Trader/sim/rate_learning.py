from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from microstructure.watch import atomic_json
from .ridge_signal import columns
from .basket import timestamp, utc
from .rate_fit import month_edges, sample
from .signals import changes, volatility


@dataclass(frozen=True)
class TrainingBlock:
    end: int
    x: np.ndarray
    y: np.ndarray


def training(view, features, first, lag, step, horizon, embargo):
    p = view.panel
    start = np.arange(first, len(p.time) - horizon - embargo, step)
    if start.size < 1 or first <= lag:
        raise ValueError("数据不足以计算标签")
    end = start + horizon
    rows = start - 1 - lag
    cumulative = p.funding.cumsum(axis=0)
    carry = cumulative[end] - cumulative[start]
    ret = (p.open[end] - p.open[start] - carry) / p.open[start]
    active = view.live[start] & view.live[end]
    market = np.nanmedian(np.where(active, ret, np.nan), axis=1, keepdims=True)
    ratio = ret - market
    std = volatility(changes(np.log(p.close), 1), 168)[rows] * np.sqrt(horizon)
    target = np.stack(
        [
            np.clip(ratio / np.maximum(std, 1e-5), -4, 4),
            np.clip(ratio, -0.5, 0.5),
        ],
        axis=2,
    )
    if not np.isfinite(target[active]).all():
        raise ValueError("标签不完整")
    return TrainingBlock(int(p.time[end[-1]]) + 3600, features[rows][active], target[active])


def fit_ridge(blocks, scoring, penalty):
    if max(b.end for b in blocks) > scoring:
        raise ValueError("标签结束时间晚于预测时间")
    x = np.concatenate([b.x for b in blocks], axis=0)
    y = np.concatenate([b.y for b in blocks], axis=0)
    mean = x.mean(axis=0, dtype=np.float64)
    scale = x.std(axis=0, dtype=np.float64).clip(1e-7)
    fit = np.clip((x - mean) / scale, -6, 6)
    ridge = Ridge(alpha=len(fit) * penalty).fit(fit, y)
    return mean, scale, ridge, fit, y


def estimate(blocks, data, first, scoring, penalty, iterations):
    mean, scale, ridge, fit, y = fit_ridge(blocks, scoring, penalty)
    values = data[first:].reshape(-1, data.shape[-1])
    inputs = np.clip((values - mean) / scale, -6, 6)
    linear = ridge.predict(inputs)
    out = {}
    for i, label in enumerate(("risk", "relative")):
        tree = HistGradientBoostingRegressor(
            max_iter=iterations,
            learning_rate=0.065,
            max_leaf_nodes=9,
            max_bins=63,
            l2_regularization=12.0,
            min_samples_leaf=max(50, len(fit) // 120),
            early_stopping=False,
            random_state=31,
        ).fit(fit, y[:, i])
        for name, prediction in (("ridge", linear[:, i]), ("tree", tree.predict(inputs))):
            block = np.zeros(data.shape[:2])
            block[first:] = prediction.reshape(block[first:].shape)
            out[f"{label}_{name}"] = block
    return out


def build(sources, root, start, end, horizons, history, capital, sample_step, penalty, iterations):
    root.mkdir(exist_ok=True, parents=True)
    windows = {n: deque(maxlen=history) for n in horizons}
    config = dict(
        start=utc(start),
        end=utc(end),
        horizons=horizons,
        history=history,
        principal=capital,
        sample_step=sample_step,
        penalty=penalty,
        iterations=iterations,
        embargo=24,
        lag=1,
        count=20,
        selection="monthly_median",
    )
    file = root / "learning.json"
    if file.exists() and json.loads(file.read_text()) != config:
        raise ValueError("预测目录中存在不同参数")
    atomic_json(file, config)
    for left, right in month_edges(start, end):
        view, first = sample(sources[int(utc(left)[:4])], str(config["count"]), left, right)
        labels, x = columns(view.panel)
        lag = config["lag"]
        for horizon, queue in windows.items():
            target = root / f"{utc(left)[:7]}-{horizon}.npz"
            if len(queue) == history and not target.exists():
                begin = first - 3
                forecast = estimate(queue, x, begin, int(view.panel.time[begin]), penalty, iterations)
                tmp = target.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez_compressed(
                        stream,
                        terms=labels,
                        symbols=view.panel.symbols,
                        time=view.panel.time,
                        prior=max(b.end for b in queue),
                        **forecast,
                    )
                tmp.replace(target)
            queue.append(training(view, x, first, lag, sample_step, horizon, config["embargo"]))
        print(utc(left)[:7], len(next(iter(windows.values()))), "months", flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--market", nargs=2, action="append", required=True)
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--horizons", nargs="+", type=int, default=[12, 48, 120])
    cli.add_argument("--history", type=int, default=12)
    cli.add_argument("--capital", type=float, default=10000.0)
    cli.add_argument("--step", type=int, default=6)
    cli.add_argument("--penalty", type=float, default=0.15)
    cli.add_argument("--iterations", type=int, default=45)
    args = cli.parse_args()
    sources = {int(year): Path(state) for year, state in args.market}
    build(
        sources,
        args.folder,
        args.start,
        args.end,
        args.horizons,
        args.history,
        args.capital,
        args.step,
        args.penalty,
        args.iterations,
    )


if __name__ == "__main__":
    main()
