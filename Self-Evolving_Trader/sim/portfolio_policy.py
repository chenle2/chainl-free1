from __future__ import annotations

from math import gcd
import numpy as np

from .adaptive import normalized
from .directional import hold
from .direction_model import rotate, scored
from .entry_confirmation import EntryRanking
from .exposure_guard import constrain, limit_reversal, short_exposure
from .market_recovery import apply, reduce_shorts
from .net_rate import factors, signals, weights


def bear_portfolio(features, policy):
    score = features["skew", policy["lookback"]]
    if "ranking" in policy:
        tilt = policy["ranking"]
        momentum = features["momentum_carry", tilt["period"]]
        risk = features["risk", tilt["period"]]
        score = (
            normalized(score)
            + tilt["momentum"] * normalized(momentum)
            + tilt["volatility"] * normalized(risk)
        )
    if not np.isfinite(score).all():
        raise ValueError("下跌阶段的选币得分无效")
    if policy.get("entry_confirmation"):
        return EntryRanking(score, policy["count"], policy["stride"])
    return weights(score, 1, "short", policy["count"])


def blend(primary, neutral, fraction):
    if primary.shape != neutral.shape or not 0 < fraction < 1:
        raise ValueError("组合维度或分配比例有误")
    return net_weights((1 - fraction) * primary, fraction * neutral)


def net_weights(first, second):
    combined = first + second
    budget = (abs(first) + abs(second)).sum(axis=1, keepdims=True)
    amount = abs(combined).sum(axis=1, keepdims=True)
    return np.clip(combined * budget / np.maximum(amount, 1e-9), -0.25, 0.25)


def mix_neutral(panel, primary, neutral, first, lag, leg):
    if "adaptive" not in leg:
        weights = hold(neutral, first, lag, leg["stride"])
        return blend(primary, weights, leg["share"]), leg["stride"], {}
    from .neutral_share import allocation as allocate_neutral

    exposure, share, score, interval = allocate_neutral(panel, neutral, first, lag, leg)
    weights = net_weights((1 - share) * primary, exposure)
    details = dict(neutral_share=float(share[-1, 0]), neutral_score=float(score[-1]))
    return weights, interval, details


def finalize(view, result, first, lag, model, predictors, neutral):
    if "relative_share" not in model:
        return result
    from .relative_share import allocation as relative_allocation

    primary, stride, event, weak, restricted, details = result
    values, scores, share, use_short = relative_allocation(
        view, primary, stride, first, lag, model, predictors, neutral
    )
    source = ("short" if use_short[-1] else "neutral") if share[-1] else None
    details = dict(
        details, relative_score=float(scores[-1]), relative_share=float(share[-1]), relative_source=source
    )
    return values, stride, event, weak, restricted, details


def market_allocation(view, value, stride, first, lag, params, reference, predictors):
    base, neutral = initial_allocation(view.panel, value, stride, first, lag, params, reference)
    return finalize(view, base, first, lag, params, predictors, neutral)


def overlay(panel, value, stride, first, lag, params, reference):
    return allocation(panel, value, stride, first, lag, params, reference)[:5]


def allocation(panel, value, stride, first, lag, params, reference):
    if "relative_share" in params:
        raise ValueError("比较相对收益需要完整市场数据，请使用 market_allocation")
    return initial_allocation(panel, value, stride, first, lag, params, reference)[0]


def initial_allocation(panel, value, stride, first, lag, params, reference):
    short = None
    neutral = None
    if "market_cycle" in params or "neutral" in params:
        features = factors(panel)
        if "market_cycle" in params:
            short = bear_portfolio(features, params["market_cycle"])
        if "neutral" in params:
            neutral = signals(features, params["neutral"])
    anchor = int(panel.time[0]) + first * panel.seconds
    config = scored(panel, params, anchor, lag)
    return apply_policy(panel, value, stride, first, lag, config, reference, short, neutral), neutral


def apply_policy(panel, value, stride, first, lag, params, reference, short, neutral):
    event = np.zeros(len(value), dtype=bool)
    weak = np.zeros(len(value), dtype=bool)
    if "market_recovery" in params:
        rule = params["market_recovery"]
        value, event = apply(panel, value, rule, first, lag)
        stride = gcd(stride, rule["check"])
    if "market_cycle" in params:
        policy = params["market_cycle"]
        if reference is None or reference.shape != panel.time.shape or not np.all(reference > 0):
            raise ValueError("缺少对齐的市场基准价格")
        price = panel.close[:, panel.symbols.index(policy["symbol"])]
        weak = hold(price < reference * (1 - policy["loss"]), first, lag, policy["check"])
        if short is None:
            raise ValueError("缺少趋势切换的空头组合")
        if policy.get("entry_confirmation"):
            if not isinstance(short, EntryRanking):
                raise ValueError("缺少入选复核所需的空头排名")
            short = short.select(first, lag)
        value = np.where(weak[:, None], hold(short, first, lag, policy["stride"]), value)
        event = event & ~weak
        stride = gcd(stride, policy["stride"], policy["check"])
    details = {}
    if "neutral" in params:
        leg = params["neutral"]
        if neutral is None or leg["stride"] < 1 or leg["mode"] != "both":
            raise ValueError("缺少多空配置或调仓周期有误")
        value, interval, details = mix_neutral(panel, value, neutral, first, lag, leg)
        stride = gcd(stride, interval)
    restricted = np.zeros_like(value, dtype=bool)
    if "short_guard" in params:
        shield = params["short_guard"]
        if "contract_loss" in shield:
            capped = limit_reversal(panel, value, first, lag, shield)
        else:
            limits = short_exposure(panel, shield["period"], shield["drop"], shield["maximum"])
            capped = constrain(value, limits, first, lag, shield["check"])
        restricted = capped > value
        value = capped
        stride = gcd(stride, shield["check"])
    before_selloff = value
    if "selloff" in params:
        rule = params["selloff"]
        trimmed = reduce_shorts(panel, value, rule, first, lag)
        restricted |= trimmed > value
        value = trimmed
        stride = gcd(stride, rule["check"])
    if "direction" in params:
        reference_weights = before_selloff if params["direction"].get("before_selloff") else value
        candidate, changed, score = rotate(reference_weights, params, first, lag)
        value = np.where(changed[:, None], candidate, value)
        details.update(direction_score=float(score[-1]), direction_long=bool(changed[-1]))
        restricted[changed] = False
        stride = gcd(stride, params["direction"]["config"]["stride"])
    return value, stride, event, weak, restricted, details
