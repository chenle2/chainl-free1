from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from .directional import hold
from .exposure_guard import exceeds_net_short, limit_reversal


def validate(model, config):
    leg = model.get("neutral", {})
    if leg.get("mode") != "both" or "contract_loss" not in model.get("short_guard", {}):
        raise ValueError("相对收益调仓需要多空组合和反弹风险限制")
    if "short" in config:
        short = config["short"]
        if "regressor" not in model or short["base"] != "ridge" or short["regime"] != "all":
            raise ValueError("空头对照需要同一岭回归模型")
        if short["stride"] != model["spec"]["members"][0]["stride"]:
            raise ValueError("两组预测的再平衡频率须一致")
    if type(config["hours"]) is not int or config["hours"] < 1:
        raise ValueError("比较区间必须为正整数小时")
    if not 0 < config["limit"] <= 1 or not 0 <= config["net_short"] < 1:
        raise ValueError("调仓幅度或净空头阈值越界")
    if not 0 <= config["cutoff"] < math.inf or not 0 < config["minimum_risk"] < math.inf:
        raise ValueError("评分门槛或风险下限无效")


def relative_score(primary, reference, hours, minimum_risk):
    if primary.shape != reference.shape or primary.ndim != 1 or hours < 1 or minimum_risk <= 0:
        raise ValueError("两个组合须使用相同的已结算小时")
    gap = reference - primary
    if not np.isfinite(gap).all():
        raise ValueError("缺少完整的组合收益")
    scores = np.zeros_like(gap, dtype=float)
    gain = np.r_[0.0, gap.cumsum()]
    risk = np.r_[0.0, np.cumsum(gap**2)]
    scale = np.sqrt(np.maximum(minimum_risk**2, risk[hours:] - risk[:-hours]))
    scores[hours - 1 :] = (gain[hours:] - gain[:-hours]) / scale
    return scores


def allocation(view, initial, stride, first, lag, model, predictors, neutral):
    from .engine import ExecutionCosts
    from .rate_fit import simulate

    config = model["relative_share"]
    validate(model, config)
    n = len(view.panel.time)
    if initial.shape != view.panel.open.shape or first < 1 + lag or stride < 1 or lag < 1:
        raise ValueError("组合决策与市场的时间不一致")
    leg = model["neutral"]
    capital = model["capital"]
    cost = ExecutionCosts(**model["scenario"]["costs"])
    if n - first < config["hours"]:
        return initial, np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool)
    if neutral is None or neutral.shape != initial.shape:
        raise ValueError("多空对照组合与基础权重不一致")
    reference = hold(neutral, first, lag, leg["stride"])

    def path(target, cadence):
        # 评分只使用独立组合的固定本金回放，避免把上一次调整的结果反馈到自身。
        return simulate(view, target, first, cadence, capital, capital, cost, lag, model["threshold"])[0]

    current = path(initial, stride)

    def strength(candidate, period):
        values = np.zeros(n)
        values[first:] = relative_score(
            current, path(candidate, period), config["hours"], config["minimum_risk"]
        )
        return hold(values, first, lag, stride)

    score = strength(reference, leg["stride"])
    use_short = np.zeros(n, dtype=bool)
    if "short" in config:
        from .ridge_signal import protected

        if predictors is None:
            raise ValueError("缺少同一时点的空头预测")
        hedge = protected(predictors, first, lag, config["short"])
        select = strength(hedge, config["short"]["stride"])
        use_short = select > score + 1e-12
        reference = np.where(use_short[:, None], hedge, reference)
        score = np.where(use_short, select, score)
    eligible = exceeds_net_short(initial, config["net_short"])
    share = np.where(eligible, config["limit"] * np.clip(score - config["cutoff"], 0, 1), 0.0)
    mixed = initial * (1 - share[:, None]) + reference * share[:, None]
    limited = limit_reversal(view.panel, mixed, first, lag, model["short_guard"])
    return np.where(share[:, None] > 0, limited, initial), score, share, use_short


def configure(model, config):
    validate(model, config)
    if "relative_share" in model:
        raise ValueError("模型已配置相对收益调仓")
    return dict(model, relative_share=dict(config))


def main():
    from microstructure.watch import atomic_json
    from .group_ledger import read
    from .model_set import save
    from .validate_accounts import load_models

    cli = argparse.ArgumentParser()
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--groups", nargs="+", required=True)
    cli.add_argument("--hours", type=int, default=72)
    cli.add_argument("--limit", type=float, default=0.25)
    cli.add_argument("--cutoff", type=float, default=0.25)
    cli.add_argument("--net-short", type=float, default=0.05)
    cli.add_argument("--minimum-risk", type=float, default=1.0)
    cli.add_argument("--include-short", action="store_true")
    args = cli.parse_args()
    _, templates = load_models(args.source, args.groups)
    rule = dict(
        hours=args.hours,
        limit=args.limit,
        cutoff=args.cutoff,
        net_short=args.net_short,
        minimum_risk=args.minimum_risk,
    )
    prefix = "relative-"
    if args.include_short:
        rule["short"] = dict(base="ridge", regime="all", switch=72, filter="squeeze", stride=6)
        prefix = "choice-"
    models = {prefix + name: configure(model, rule) for name, model in templates.items()}
    revisions = save(args.output, models)
    registry = args.output / "versions.json"
    existing = read(registry) if registry.is_file() else {}
    atomic_json(registry, {**existing, **revisions})
    print(list(revisions))


if __name__ == "__main__":
    main()
