from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from microstructure.watch import atomic_json
from .directional import hold
from .exposure_guard import exceeds_net_short
from .signals import changes, volatility


def trigger(panel, period, loss, duration):
    if period < 1 or loss <= 0 or duration < 1:
        raise ValueError("市场跌幅或观察时长无效")
    moves = changes(np.log(panel.close), period)
    market = np.median(moves, axis=1)
    event = market < -loss
    recent = pd.Series(event).rolling(window=duration, min_periods=1).max().to_numpy(dtype=bool)
    return recent[:, None]


def reduce_shorts(panel, target, rule, first, lag):
    length = rule["period"]
    live = rule["check"]
    if min(length, live, rule["volatility_hours"]) < 1 or min(rule["floor"], rule["deviations"]) <= 0:
        raise ValueError("跌幅观察窗口或阈值有误")
    if not 0 <= rule["rising_share"] <= 1 or not 0 <= rule["net_short"] < 1:
        raise ValueError("上涨合约比例或净空头阈值越界")
    log_price = np.log(panel.close)
    median = np.median(changes(log_price, 1), axis=1, keepdims=True)
    typical = volatility(median, rule["volatility_hours"]) * np.sqrt(length)
    returns = changes(log_price, length)
    change = np.median(returns, axis=1, keepdims=True)
    breadth = (returns > 0).mean(axis=1, keepdims=True)
    loss = change < -np.maximum(rule["floor"], rule["deviations"] * typical)
    available = hold(loss & (breadth <= rule["rising_share"]), first, lag, live)
    reduce = available & exceeds_net_short(target, rule["net_short"])[:, None]
    longs = np.maximum(target, 0.0).sum(axis=1, keepdims=True)
    shorts = np.maximum(-target, 0.0).sum(axis=1, keepdims=True)
    scale = longs / np.maximum(shorts, 1.0e-9)
    return np.where(reduce & (target < 0), target * scale, target)


def apply(panel, raw, spec, first, lag):
    if not 0 <= spec["long_fraction"] <= 1 or spec["check"] < 1:
        raise ValueError("切换权重或检查间隔无效")
    active = trigger(panel, spec["period"], spec["log_loss"], spec["duration"])
    use_long = hold(active, first, lag, spec["check"])
    target = np.where(
        use_long, spec["long_fraction"] / len(panel.symbols) + (1 - spec["long_fraction"]) * raw, raw
    )
    return target, use_long[:, 0]


def configure(template, policy, lead, reinvest):
    if template["spec"]["kind"] != "rate" or template["spec"]["seconds"] != 3600:
        raise ValueError("只支持小时组合账户")
    if not 60 <= lead <= 3300 or policy["period"] + policy["duration"] > 960:
        raise ValueError("决策时间或预热窗口无效")
    if not 0 <= policy["long_fraction"] <= 1 or min(policy.values()) <= 0:
        raise ValueError("策略参数须大于零，分配比例不超过 1")
    return dict(template, market_recovery=dict(policy), lead_sec=lead, reinvest=reinvest)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--period", type=int, default=24)
    cli.add_argument("--log-loss", type=float, default=0.08)
    cli.add_argument("--duration", type=int, default=72)
    cli.add_argument("--check", type=int, default=6)
    cli.add_argument("--long-fraction", type=float, default=1.0)
    cli.add_argument("--lead", type=int, default=480)
    cli.add_argument("--reinvest", action="store_true")
    args = cli.parse_args()
    template = json.loads(args.base.read_text())
    policy = dict(
        period=args.period,
        log_loss=args.log_loss,
        duration=args.duration,
        check=args.check,
        long_fraction=args.long_fraction,
    )
    model = configure(template, policy, args.lead, args.reinvest)
    if args.output.exists() and json.loads(args.output.read_text()) != model:
        cli.error("目标路径已有不同配置")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    atomic_json(args.output, model)


if __name__ == "__main__":
    main()
