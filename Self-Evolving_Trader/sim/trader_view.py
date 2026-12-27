from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math

import numpy as np

from .action_effect import revised_choice
from .risk_evidence import risk_evidence


ACTIONS = {
    "scheduled": "执行原策略",
    "defer": "暂缓调仓并保持原数量",
    "half": "原持仓减半",
    "focus": "风险贡献较大的合约减半",
    "exit": "退出已有持仓",
}
RECIPES = ("极速上涨", "极速下跌", "上涨通道", "下跌通道", "震荡区间")


@dataclass(frozen=True)
class Situation:
    uid: str
    model: str
    stamp: int
    cutoff: int
    issued: int
    scope: str
    cycle: str
    regime: str
    due: bool
    available: bool
    gross: float
    net: float
    planned: float
    turnover: float
    estimate: float
    breadth: float
    impulse: float
    ratio: float
    pressure: float
    trend: float
    breadth_short: float
    largest: str | None
    held: float
    relative: float
    imbalance: float
    vulnerable: tuple
    adverse_flow: float
    funding: float
    activity: float
    interest: float | None
    premium: float | None
    external: int
    funding_cost: float
    prior_orders: int


def checksum(value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def label(view):
    side = view["slot"] % 3
    if side == 1:
        return RECIPES[4]
    fast = view["volatility_ratio"] > 1.35 and abs(view["impulse"]) >= 1.25
    if side == 0:
        return RECIPES[1] if fast else RECIPES[3]
    return RECIPES[0] if fast else RECIPES[2]


def input_packet(signal, portfolio, capital, published, phase):
    stamp = signal["boundary"]
    cutoff = signal["input_end"]
    if not cutoff <= published < stamp or cutoff != stamp - 3600:
        raise ValueError("决策时点与行情截止时间不符")
    allocation = signal.get("allocation") or {}
    plan = allocation.get("requested")
    if phase == "原始决策" and plan is None:
        plan = allocation.get("weights")
    if portfolio:
        due = allocation.get("scheduled", allocation.get("due", False))
        weights = plan
    else:
        due = allocation.get("due", True)
        weights = allocation.get("weights")
        if weights is None and not signal.get("conditional"):
            weights = signal.get("side")
        if weights is not None:
            weights = {k: v / len(weights) for k, v in weights.items()}
    return dict(
        boundary=stamp,
        input_end=cutoff,
        issued=published,
        capital=capital,
        requested=weights,
        scheduled=bool(due),
        conditional=bool(signal.get("conditional")),
    )


def known_positions(orders, symbols, issued):
    positions = dict.fromkeys(symbols, 0.0)
    last = 0
    n = 0
    for trade in orders:
        if trade["ts"] >= issued * 1000:
            continue
        positions[trade["symbol"]] += trade["quantity"]
        last = max(trade["ts"], last)
        n += 1
    if last >= issued * 1000:
        raise ValueError("引用了尚未发生的成交")
    return positions, n


def prepare(uid, model, packet, holdings, prior, view, scope, cost):
    scene, _ = prepare_with_evidence(uid, model, packet, holdings, prior, view, scope, cost)
    return scene


def prepare_with_evidence(uid, model, packet, holdings, prior, view, scope, cost):
    names = view["symbols"]
    stamp = packet["boundary"]
    if (
        view["asof"] != packet["input_end"]
        or not view["asof"] <= packet["issued"] < stamp
        or set(holdings) != set(names)
        or len(names) != 20
        or len(set(names)) != 20
    ):
        raise ValueError("情景特征、预测与持仓不一致")
    capital = packet["capital"]
    old = np.asarray([holdings[s] for s in names]) * np.asarray(view["close"]) / capital
    forecast = packet["requested"]
    due = packet["scheduled"]
    target = old
    if forecast is not None and due:
        if set(forecast) != set(names):
            raise ValueError("信号合约清单有误")
        target = np.asarray([forecast[k] for k in names])
    if not np.isfinite(old).all() or not np.isfinite(target).all():
        raise ValueError("交易判断输入含缺失值")
    gross = float(np.sum(abs(old)))
    net = float(old.sum())
    turn = float(abs(target - old).sum())
    cost_bps = cost["commission"] + cost["spread"] / 2 + cost["slippage"]
    fee = capital * turn * cost_bps / 1.0e4
    flow = np.asarray(view["imbalance"])
    relative = np.asarray(view["relative"])
    risk = np.asarray(view["risk"])
    costs = np.asarray(view["funding_by_symbol"])
    activity = np.asarray(view["activity"])
    side = np.sign(old)
    weighted = abs(old) * risk
    j = int(weighted.argmax())
    has = gross > 1.0e-8
    records = risk_evidence(view, old)
    vulnerable = tuple(item["symbol"] for item in records)
    adverse_flow = float(np.sum(abs(old)[side * flow < -0.05])) / max(gross, 1.0e-8)
    metrics = view["metrics"][j]
    scene = Situation(
        uid,
        model,
        stamp,
        view["asof"],
        packet["issued"],
        scope,
        label(view),
        view["regime"],
        due,
        forecast is not None,
        gross,
        net,
        float(target.sum()),
        turn,
        float(fee),
        view["breadth"],
        view["impulse"],
        view["volatility_ratio"],
        view["flow"],
        view["trend"],
        view["factors"]["breadth_6"] + 0.5,
        names[j] if has else None,
        float(old[j]),
        float(relative[j]),
        float(flow[j]),
        vulnerable,
        adverse_flow,
        float(costs[j]),
        float(activity[j]),
        metrics[1] if has else None,
        metrics[0] if has else None,
        view["external"],
        math.fsum(old * costs),
        prior,
    )
    return scene, records


def assess(scene):
    active = scene.net if abs(scene.net) >= 0.15 else scene.planned
    sign = float(np.sign(active))
    against = sign * scene.impulse < -0.85
    sustained = sign * (scene.breadth_short - 0.5) < -0.15
    tape = sign * scene.pressure < -0.025
    rebound = sign * scene.trend < -0.75 and sign * scene.impulse > 0.25
    risk = abs(active) > 0.35
    has = scene.gross > 0.08
    if risk and against and sustained and tape and scene.ratio > 1.6:
        return (
            "剧烈逆向",
            "exit" if has else "defer",
            "短周期涨跌幅、涨跌分布和主动成交方向同时不利，波动率也在扩大。",
            "若短周期趋势和主动成交方向恢复一致，再按原约束评估入场。",
        )
    if risk and against and (sustained or tape):
        return (
            "逆向扩散",
            "half" if has else "defer",
            "六小时走势与单边敞口相反，市场宽度或主动成交也指向同一风险。",
            "若逆向走势收窄且主动买卖量恢复平衡，再评估恢复仓位。",
        )
    if scene.vulnerable and has:
        return (
            "个别合约逆向",
            "focus",
            "、".join(scene.vulnerable) + " 的相对走势与持仓方向相反，主动成交或资金费进一步增加了持有风险。",
            "若该合约相对走势和主动成交重新支持原方向，取消局部减仓。",
        )
    if (
        scene.due
        and scene.available
        and scene.turnover > 0.8
        and abs(scene.impulse) < 0.4
        and scene.ratio < 0.8
        and abs(scene.pressure) < 0.015
    ):
        return (
            "低波动高换手",
            "defer",
            "换仓金额较大，近期波动偏低，市场方向和主动成交都缺少确认。",
            "若个别合约出现足够的相对收益，或趋势和主动成交量重新一致，恢复原计划。",
        )
    if risk and rebound:
        return (
            "逆势反弹",
            "scheduled",
            "短周期反弹支持当前方向，长期趋势仍相反，暂按原规则控制仓位。",
            "反弹消退且涨跌分布转弱时重新评估敞口。",
        )
    if risk and sign * scene.impulse > 0.4 and sign * scene.pressure > 0:
        return (
            "趋势延续",
            "scheduled",
            "短周期动量与主动成交方向支持原有风险敞口，保留计划中的获利机会。",
            "若六小时动量转向，且至少三分之二合约同向变化，重新评估仓位。",
        )
    if abs(active) < 0.25:
        return (
            "相对收益",
            "scheduled",
            "组合方向敞口较小，优先检查多空两侧的相对表现，维持原本的选币和换仓规则。",
            "出现多空两侧显著失衡或多项合约信号同步恶化时重新评估。",
        )
    return (
        "信号分歧",
        "scheduled",
        "方向、成交量和涨跌分布尚未形成一致的反向信号，保留原仓位管理规则。",
        "若逆向走势扩散至多数合约且主动成交同步转向，再评估减仓。",
    )


def cautions(scene, action):
    if action == "defer":
        return "市场整体平静时仍可能出现币种间的相对收益，等待会推迟建仓。"
    if action == "focus":
        return "个别合约可能均值回归，局部减仓还会改变组合净敞口。"
    if action in ("half", "exit"):
        return "若行情迅速反转，减仓会损失反弹收益，恢复仓位还要再次支付成本。"
    if scene.largest:
        risk = "多头" if scene.held > 0 else "空头"
        return f"{scene.largest} {risk}的仓位与波动率乘积最大，单一合约逆向仍可能主导组合亏损。"
    if scene.available:
        return "首次建仓需要承担完整交易成本，短期波动可能无法覆盖这些成本。"
    return "缺少原始目标权重，交易成本与方向暴露需要根据后续回执复核。"


def decision(scene, precedents):
    situation, proposed, argument, exit_if = assess(scene)
    initial = proposed
    references = []
    for row in precedents:
        if (
            row["available_ms"] >= scene.stamp * 1000
            or row["end"] > scene.cutoff
            or row["model"] != scene.model
        ):
            raise ValueError("引用了决策后才生效的经验")
        references.append(row["card_id"])
    proposed, revision = revised_choice(initial, precedents, 4)
    observation = f"24 小时内 {round(scene.breadth * 20)} 个合约上涨，六小时动量为 {scene.impulse:+.2f} 个历史均方根波动单位，主动买卖量差占比 {scene.pressure:+.2%}。"
    exposure = f"按上一可用收盘价估算，持仓总额占初始本金 {scene.gross:.1%}，净敞口占 {scene.net:+.1%}。"
    if scene.available and scene.due:
        exposure += f"按原目标权重估算，单次调整成本约 {scene.estimate:.2f} USDT。"
    context = asdict(scene)
    context["vulnerable"] = list(scene.vulnerable)
    return dict(
        scene=context,
        method="分开检验暂缓与减仓",
        category=situation,
        initial=initial,
        choice=proposed,
        reason=observation + exposure + argument,
        objection=cautions(scene, initial),
        invalidate=exit_if,
        references=references,
        revision=revision,
        rule=ACTIONS[proposed],
        alternatives=[v for k, v in ACTIONS.items() if k != proposed],
    )
