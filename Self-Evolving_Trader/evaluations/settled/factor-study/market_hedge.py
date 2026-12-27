from __future__ import annotations

from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pandas as pd
import numpy as np

from sim.basket import utc, timestamp
from sim.rate_fit import month_edges
from sim.regime_replay import risk_metrics
from sim.strategy_replay import PathResult
from sim.rate_audit import write_csv

from iteration_study import matched, STUDY

PRIMARY = "confirmation.confirm-adaptive-6h-direction-first-selloff-momentum"
SCOPE = (
    PRIMARY,
    "aligned.ridge-short",
    "adaptive.adaptive-direction-blend-volatility",
    "aligned.growth-mix",
    "original.equal-short",
    "participation.global-accounts-buffer",
)
BASE = ("BTCUSDT", "ETHUSDT")
TAG = (
    "保持原组合",
    "直接压低净仓",
    "等额合约对冲",
    "两大合约对冲",
    "按敏感度对冲",
    "分散冲突方向",
    "仅在方向冲突时对冲",
    "仅高波动逆向时对冲",
    "顺势增强",
    "调整高敏感度仓位",
)


def sensitivity(ctx):
    change = np.clip(ctx.returns, -0.12, 0.12)
    market = np.median(change, axis=1, keepdims=True)
    weights = pd.DataFrame(change * market).rolling(168, min_periods=80).mean().to_numpy()
    level = pd.DataFrame(market * market).rolling(168, min_periods=80).mean().to_numpy()
    return np.clip((weights + level * 0.30) / np.maximum(1.0e-8, level * 1.30), 0.0, 3.0)


def cap(weights, redistribute):
    if redistribute:
        weights = weights / np.maximum(abs(weights).sum(axis=1, keepdims=True), 1.0e-6)
    return np.clip(weights / np.maximum(1.0, abs(weights).sum(axis=1, keepdims=True)), -0.25, 0.25)


def moves(ctx, point, base, beta):
    net = base.sum(1, keepdims=True)
    react = (base * beta[point]).sum(1, keepdims=True)
    soft = np.zeros_like(base)
    for label in BASE:
        soft[:, ctx.names.index(label)] = 0.5
    stable = soft / np.maximum(0.35, (soft * beta[point]).sum(1, keepdims=True))
    broad = np.full_like(base, 1.0 / base.shape[1])
    both = np.where(np.sign(base) == np.sign(net), base, 0.0)
    scale = both * abs(net) / np.maximum(1.0e-9, abs(both).sum(1, keepdims=True))
    sentiment = ctx.regime[point, None] % 3 - 1
    risk = ctx.matrix[point, ctx.labels.index("relative_risk"), None]
    speed = ctx.matrix[point, ctx.labels.index("market_6"), None]
    width = ctx.matrix[point, ctx.labels.index("breadth_6"), None]
    against = (np.sign(react) * speed < -0.85) & (np.sign(react) * width < -0.15)
    unfavorable = np.sign(react) * sentiment < 0
    shrink = np.where(np.sign(base) == np.sign(react), np.clip(beta[point] - 1.0, 0.0, 1.0), 0.0)
    yield TAG[0], 0.0, base
    for x in (0.25, 0.5, 1.0):
        yield TAG[1], x, cap(base - x * scale, False)
        yield TAG[2], x, cap(base - x * net * broad, False)
        yield TAG[3], x, cap(base - x * net * soft, False)
        yield TAG[4], x, cap(base - x * react * stable, False)
        yield TAG[5], x, cap(np.where(unfavorable, base - x * react * stable, base), False)
        yield TAG[6], x, cap(np.where(against, base - x * react * stable, base), False)
        yield TAG[7], x, cap(np.where(against & (risk > 1.35), base - x * react * stable, base), False)
        yield TAG[8], x, cap(base + x * 0.25 * sentiment * soft, False)
        yield TAG[9], x, cap(base * (1.0 - x * shrink), False)


def run(bounds):
    a, b = bounds
    output = []
    beta = None
    for trial in matched(a, b, False):
        name = trial.profile.key
        if name not in SCOPE:
            continue
        if beta is None:
            beta = sensitivity(trial.context)
        for phase in range(6):
            x = replace(trial, profile=replace(trial.profile, phase=phase))
            month = x.market
            fixed = replace(month, models={name: dict(month.models[name], reinvest=False)})
            for lag in (1, 2):
                target = x.propose(lag)
                assert target.stride == 6
                slots = target.slots
                for tag, amount, weights in moves(trial.context, slots, target.proposals[0], beta):
                    assert np.isfinite(weights).all() and np.max(abs(weights).sum(1)) <= 1.0 + 1.0e-8
                    pending = np.zeros_like(target.prepared)
                    pending[slots] = weights
                    sens = (weights * beta[slots]).sum(1)
                    for condition, cost in (
                        (("正常", trial.profile.cost), ("压力", trial.higher))
                        if lag == 1
                        else (("滞后", trial.profile.cost),)
                    ):
                        pnl, stats, low, cut = fixed.settle(name, phase, lag, cost, 10000.0, (pending, 6))
                        metrics = risk_metrics(
                            PathResult(pnl, stats[2], stats[3], stats[4], stats[7], cut, low), 10000.0
                        )
                        output.append(
                            [
                                utc(a)[:7],
                                name,
                                phase,
                                condition,
                                tag,
                                amount,
                                len(pnl),
                                *metrics.tolist(),
                                np.mean(abs(sens)),
                                np.mean(abs(weights.sum(1))),
                            ]
                        )
    print(utc(a)[:7], len(output), flush=True)
    return output


if __name__ == "__main__":
    jobs = month_edges(timestamp("2024-01-01"), timestamp("2026-12-25"))
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as pool:
        data = sum(pool.map(run, jobs), [])
    write_csv(
        STUDY / "classification/market-hedges.csv",
        [
            "月份",
            "账户",
            "启动",
            "情景",
            "模型",
            "调整比例",
            "时长",
            "净收益",
            "最大回撤",
            "费用",
            "资金费",
            "成交数",
            "名义持仓",
            "耗尽时间",
            "最低不利估值",
            "亏损合计",
            "盈利合计",
            "市场敏感度",
            "净仓位比例",
        ],
        data,
    )
    print(len(data), sum(row[13] >= 0 for row in data), flush=True)
