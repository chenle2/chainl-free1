from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .market_state import Context


@dataclass(frozen=True)
class Alternative:
    key: str
    label: str
    effect: str
    external: bool


RULES = (
    Alternative("original", "保持原策略", "对照", False),
    Alternative("lighter", "总仓位减半", "仓位分配", False),
    Alternative("direction", "压低单边敞口", "市场方向", False),
    Alternative("adverse", "趋势逆向时降低敞口", "市场方向", False),
    Alternative("uniform", "同方向持仓等分", "仓位分配", False),
    Alternative("spread", "分散至同组其他合约", "选币", False),
    Alternative("cap", "限制集中持仓", "仓位分配", False),
    Alternative("volatility", "减少相对高波动持仓", "仓位分配", False),
    Alternative("momentum", "减持相对弱势方向", "选币", False),
    Alternative("flow", "主动买卖量逆向时减仓", "成交量", False),
    Alternative("funding", "资金费高时减仓", "资金费", False),
    Alternative("turnover", "减少小额换仓", "交易成本", False),
    Alternative("premium", "高溢价多头及高折价空头减仓", "合约溢价", True),
    Alternative("interest", "持仓激增且价格逆向时减仓", "持仓量", True),
    Alternative("accounts", "全体账户偏向同方向时减仓", "账户多空比", True),
    Alternative("relative", "大户相对持仓逆向时减仓", "大户持仓", True),
    Alternative("pause", "本期空仓", "择时", False),
)
INDEX = {v.key: j for j, v in enumerate(RULES)}


def preference(raw, sign, limit):
    signed = np.maximum(sign * raw, 0.0)
    total = signed.sum(axis=1, keepdims=True)
    eligible = signed > 1.0e-9
    count = eligible.sum(axis=1, keepdims=True)
    same = np.where(eligible, total / np.maximum(1, count), 0.0)
    common = total / raw.shape[1]
    subset = np.minimum(signed, limit * 0.6)
    return signed, same, common, subset


def transform(targets, context: Context, slots, limit):
    values = np.asarray(targets, dtype=float)
    if values.shape != (len(slots), len(context.names)) or not np.all(np.isfinite(values)):
        raise ValueError("模型持仓与交易时点未对齐")
    if (
        not len(slots)
        or np.min(slots) < 168
        or np.max(slots) >= len(context.clock)
        or np.any(np.diff(slots) <= 0)
    ):
        raise ValueError("信号周期或时间轴无效")
    if np.abs(values).sum(1).max() > 1.000001 or not 0 < limit <= 1.0:
        raise ValueError("策略名义敞口或合约上限无效")
    long, uniform_buy, index_buy, cap_buy = preference(values, 1.0, limit)
    short, uniform_sell, index_sell, cap_sell = preference(values, -1.0, limit)
    net = values.sum(axis=1, keepdims=True)
    heavy = np.where(net >= 0, long, -short)
    gross = abs(heavy).sum(axis=1, keepdims=True)
    hedged = values - 0.60 * heavy * abs(net) / np.maximum(gross, 1.0e-9)
    state = context.regime[slots, None] % 3 - 1
    unit = np.sign(values)
    rel = context.relative[slots]
    risk = context.risk[slots]
    median_risk = np.median(risk, axis=1, keepdims=True)
    flow = context.imbalance[slots]
    cost = context.funding[slots]
    pressure = context.accounts[slots] - np.median(context.accounts[slots], axis=1, keepdims=True)
    apart = context.size_spread[slots] - np.median(context.size_spread[slots], axis=1, keepdims=True)
    correct = np.where(unit * state < 0, values * 0.5, values)
    prev = np.vstack([np.zeros_like(values[:1]), values[:-1]])
    small = (unit * prev > 0) & (abs(values - prev) < 0.025)
    smooth = np.where(small, 0.5 * (values + prev), values)
    smooth = smooth / np.maximum(abs(smooth).sum(axis=1, keepdims=True), 1.0)
    adjusted = {
        "original": values,
        "lighter": values * 0.5,
        "direction": hedged,
        "adverse": correct,
        "uniform": uniform_buy - uniform_sell,
        "spread": 0.65 * values + 0.35 * (index_buy - index_sell),
        "cap": cap_buy - cap_sell,
        "volatility": values * np.clip(1.5 * median_risk / np.maximum(risk, 1.0e-7), 0.35, 1.0),
        "momentum": np.where(unit * rel < -0.75, values * 0.5, values),
        "flow": np.where(unit * flow < -0.05, values * 0.5, values),
        "funding": np.where(unit * cost > 4.0, values * 0.5, values),
        "turnover": smooth,
        "premium": np.where(unit * context.premium[slots] > 15.0, values * 0.5, values),
        "interest": np.where((context.interest[slots] > 10.0) & (unit * rel < -0.25), values * 0.5, values),
        "accounts": np.where(unit * pressure > 0.25, values * 0.5, values),
        "relative": np.where(unit * apart < -0.25, values * 0.5, values),
        "pause": np.zeros_like(values),
    }
    matrix = np.stack([adjusted[rule.key] for rule in RULES])
    for j, key in enumerate(("premium","interest","accounts","relative")):
        matrix[INDEX[key]] = np.where(context.availability[slots,:,j],matrix[INDEX[key]],values)
    matrix[1:] = np.clip(matrix[1:], -limit, limit)
    if not np.isfinite(matrix).all() or np.max(abs(matrix).sum(axis=2)) > 1.000001:
        raise ValueError("候选策略风险敞口异常")
    return matrix
