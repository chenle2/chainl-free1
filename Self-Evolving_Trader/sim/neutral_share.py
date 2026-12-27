from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .signals import changes


def validate(leg, first, lag):
    params = leg["adaptive"]
    history, horizon = params["hours"], leg["stride"]
    if not all(type(v) is int and v > 0 for v in (lag, history, horizon, leg["lookback"])):
        raise ValueError("多空组合需要完整的小时周期")
    if leg["mode"] != "both" or not 0 < leg["share"] <= 0.5:
        raise ValueError("动态多空组合的基准占比须大于零且不超过一半")
    spacing = params["spacing"] if "spacing" in params else horizon
    if type(spacing) is not int or spacing < 1 or horizon % spacing:
        raise ValueError("分批调仓间隔须整除持仓周期")
    if first < history + horizon + 2 * lag + leg["lookback"] + (horizon - spacing):
        raise ValueError("调仓前的多空组合观测时间不足")
    if not 0 < params["clip"] <= 1 or not 0 <= params["cost_bps"] < 10000:
        raise ValueError("多空组合的收益截断值或成本无效")
    if not 0 < params["sensitivity"] < math.inf:
        raise ValueError("调整多空占比的收益阈值无效")
    return spacing


def allocation(panel, neutral, first, lag, leg):
    spacing = validate(leg, first, lag)
    if neutral.shape != panel.open.shape or first - lag > len(neutral):
        raise ValueError("多空信号与行情窗口未对齐")
    params = leg["adaptive"]
    history, horizon = params["hours"], leg["stride"]
    close = np.arange(horizon + lag, len(neutral))
    opened = close + 1 - horizon
    funding = np.cumsum(panel.funding, axis=0)
    # 开仓当小时的资金费由调仓前的持仓承担。
    change = panel.close[close] - panel.open[opened] - (funding[close] - funding[opened])
    bounded = np.clip(change / panel.open[opened], -params["clip"], params["clip"])
    observed = np.zeros(len(neutral))
    observed[close] = (neutral[opened - 1 - lag] * bounded).sum(axis=1) - params["cost_bps"] / 1e4
    average = changes(observed.cumsum(), history) / history
    if not np.isfinite(average).all():
        raise ValueError("多空组合的已结算样本缺失")
    fraction = leg["share"] * (1 + np.clip(average / params["sensitivity"], -1.0, 1.0))
    rows = np.arange(len(average))
    tick = rows - (rows - first + 1 + lag) % spacing
    weights = np.zeros_like(neutral, dtype=float)
    size = np.zeros(len(rows))
    scores = np.zeros(len(rows))
    for delay in range(0, horizon, spacing):
        sample = np.maximum(0, tick - delay)
        weights += neutral[sample] * fraction[sample, None]
        size += fraction[sample]
        scores += average[sample]
    n = horizon // spacing
    return weights / n, size[:, None] / n, scores / n, spacing


def configure(model, params):
    if "neutral" not in model or "adaptive" in model["neutral"]:
        raise ValueError("需要采用固定多空占比的基础模型")
    leg = dict(model["neutral"], adaptive=params)
    validate(leg, 40 * 24, model["lag_hours"])
    return dict(model, neutral=leg)


def main():
    from microstructure.watch import atomic_json
    from .model_set import save
    from .validate_accounts import load_models

    cli = argparse.ArgumentParser()
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--groups", required=True, nargs="+")
    cli.add_argument("--hours", type=int, default=168)
    cli.add_argument("--clip", type=float, default=0.2)
    cli.add_argument("--cost-bps", type=float, default=20.0)
    cli.add_argument("--sensitivity", type=float, default=0.02)
    cli.add_argument("--spacing", type=int)
    args = cli.parse_args()
    _, base = load_models(args.source, args.groups)
    params = dict(hours=args.hours, clip=args.clip, cost_bps=args.cost_bps, sensitivity=args.sensitivity)
    prefix = "adaptive-"
    if args.spacing is not None:
        params["spacing"] = args.spacing
        prefix = f"adaptive-{args.spacing}h-"
    derived = {prefix + name: configure(model, params) for name, model in base.items()}
    hashes = save(args.output, derived)
    path = args.output / "versions.json"
    versions = json.loads(path.read_text()) if path.exists() else {}
    atomic_json(path, {**versions, **hashes})
    print(list(hashes))


if __name__ == "__main__":
    main()
