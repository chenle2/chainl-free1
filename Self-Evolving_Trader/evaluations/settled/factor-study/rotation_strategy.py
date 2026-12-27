from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from sim.entry_filter import (
    EntryRules,
    EntrySignals,
    FlowHistory,
    PositionInputs,
    candidate,
    rolling,
    select_month,
)
from sim.exit_capacity import ExitPlan, ExitRule, exit_rule, exit_targets
from sim.holding_filter import HoldingRules, InterestHistory, expansion_rule, reconsider
from sim.interest_turnover import TurnoverPolicy
from sim.portfolio_rotation import RiskRule, RiskSignal, combine_targets, limit_short, observe_risk
from sim.position_overlay import distribute
from sim.position_signals import standardized


@dataclass(frozen=True)
class RotationProfile:
    entry: EntryRules
    holding: HoldingRules
    turnover: TurnoverPolicy
    risk: RiskRule
    interval: int
    smoothing_hours: int
    tilt_before_netting: bool
    sample_count: int


@dataclass(frozen=True)
class DeliveryPolicy:
    normal: ExitRule
    final_hours: int
    accelerated_pace: int


@dataclass(frozen=True)
class MinuteInterest:
    time: np.ndarray
    quantity: np.ndarray


@dataclass(frozen=True)
class RotationPlan:
    targets: np.ndarray
    interval: int
    active: np.ndarray
    raw: np.ndarray
    plans: np.ndarray
    phase_targets: np.ndarray
    coverage: np.ndarray
    score: np.ndarray
    rejected: np.ndarray
    closing: np.ndarray
    warnings: RiskSignal


@dataclass(frozen=True)
class QuantityPlan:
    goal: np.ndarray
    delivery: ExitPlan
    accelerated: np.ndarray
    limited: np.ndarray


def profile(version):
    settings = {
        9: (2, 0.0, 0, False, 0.01),
        25: (2, 0.75, 0, False, 0.01),
        43: (2, 0.75, 6, False, 0.02),
        52: (1, 0.75, 0, True, 0.01),
        53: (1, 0.75, 0, True, 0.015),
    }
    if version not in settings:
        raise ValueError("缺少对应的轮换方法")
    interval, strength, hours, early, turn = settings[version]
    return RotationProfile(
        replace(candidate(), turnover_threshold=turn),
        expansion_rule(),
        TurnoverPolicy(24, 16, 0.25, 2.0, strength),
        RiskRule(6, 0.25, "opening", 0.05),
        interval,
        hours,
        early,
        8,
    )


def delivery_policy(delay, rate):
    return DeliveryPolicy(exit_rule(delay, rate), 8, 3)


def aligned_interest(times, samples, minimum):
    if samples.quantity.ndim != 2 or len(samples.quantity) != len(times) * 12:
        raise ValueError("每个整点需提供十二次五分钟持仓观测")
    if not np.array_equal(samples.time, np.arange(times[0] - 7200, times[-1] - 3600, 300)):
        raise ValueError("五分钟持仓量与决策截止时刻未对齐")
    x = samples.quantity.astype(np.float64, copy=False)
    if np.isinf(x).any() or (x < 0.0).any() or type(minimum) is not int or not 1 <= minimum <= 12:
        raise ValueError("未平仓量或有效样本门槛无效")
    values = x.reshape(len(times), 12, -1)
    valid = np.isfinite(values) & (values > 0.0)
    counts = valid.sum(1)
    log = np.log(np.where(valid, values, 1.0)).sum(1)
    return np.divide(log, counts, out=np.full_like(log, np.nan), where=counts >= minimum)


def turnover(history, flows, active, settings):
    params = settings.turnover
    window = settings.smoothing_hours
    if (
        type(window) is not int
        or window < 0
        or type(params.history_hours) is not int
        or not 1 <= params.history_hours <= 168
    ):
        raise ValueError("周转指标窗口无效")
    if (
        type(params.required_symbols) is not int
        or params.required_symbols < 2
        or not 0.0 < params.winsor <= 3.0
        or not 0.0 <= params.strength <= 2.0
        or not 0.0 < params.limit <= 0.25
    ):
        raise ValueError("周转指标参数无效")
    quantity = rolling(flows.futures_total, params.history_hours)
    ok = (quantity > 0.0) & np.isfinite(history) & active
    raw = np.where(ok, np.log(np.where(ok, quantity, 1.0)) - history, np.nan)
    if window:
        past = np.full_like(raw, np.nan)
        if len(raw) > window:
            windows = np.lib.stride_tricks.sliding_window_view(raw[:-1], window, axis=0)
            past[window:] = np.mean(windows, axis=-1)
        ok &= np.isfinite(past)
        raw = past
    ok &= ok.sum(1, keepdims=True) >= params.required_symbols
    scores = np.clip(standardized(np.where(ok, raw, np.nan)), -params.winsor, params.winsor)
    return scores, ok


def allocated_shorts(original, scores, eligible, params):
    if params.strength == 0.0:
        return original.copy()
    selected = eligible & (original < 0.0)
    size = np.where(selected, -original, 0.0)
    budget = size.sum(1, keepdims=True)
    shares = distribute(size * np.exp(params.strength * scores), budget, params.limit)
    shares = np.where(selected.sum(1, keepdims=True) > 1, shares, size)
    if np.max(abs(shares.sum(1, keepdims=True) - budget)) > 1.0e-8:
        raise ValueError("调权改变了同侧资金总额")
    return np.where(selected, -shares, original)


def rotation(
    inputs: PositionInputs,
    flows: FlowHistory,
    interest: InterestHistory,
    samples: MinuteInterest,
    settings: RotationProfile,
    start: int,
):
    if (
        type(start) is not int
        or type(settings.interval) is not int
        or not 0 <= start < settings.interval
        or settings.holding.stride != settings.entry.stride
    ):
        raise ValueError("信号更新周期或启动相位无效")
    entries: EntrySignals = select_month(inputs, flows, settings.entry)
    held = reconsider(inputs.decision, entries, interest, settings.holding)
    n = len(inputs.decision)
    logged = aligned_interest(inputs.decision, samples, settings.sample_count)
    if logged.shape != entries.targets.shape or not np.allclose(
        logged, interest.log_quantity[-n:], rtol=0.0, atol=1.0e-5, equal_nan=True
    ):
        raise ValueError("五分钟持仓量与小时档案不一致")
    scores, valid = turnover(logged, flows, inputs.live[-n:], settings)
    inner = held.targets
    if settings.tilt_before_netting:
        inner = allocated_shorts(inner, scores, valid, settings.turnover)
    raw = combine_targets(held.targets, settings.holding.stride, settings.interval)
    targets = (
        combine_targets(inner, settings.holding.stride, settings.interval)
        if settings.tilt_before_netting
        else allocated_shorts(raw, scores, valid, settings.turnover)
    )
    if (
        not np.isfinite(targets).all()
        or np.max(abs(targets)) > 0.25000001
        or np.max(abs(targets).sum(1)) > 1.00000001
        or np.max(abs(raw.sum(1) - targets.sum(1))) > 1.0e-8
    ):
        raise ValueError("合并后的投资组合违反资金约束")
    enabled = np.arange(n) % settings.interval == start
    width = settings.risk.window
    observations = []
    for row, t in enumerate(inputs.decision):
        i = len(inputs.candles) - n + row
        observations.append(
            observe_risk(
                inputs.candles[i - width : i + 1], inputs.closes[i - width : i + 1], t, settings.risk
            )
        )
    monitoring = RiskSignal(
        *[np.stack([getattr(item, k) for item in observations]) for k in ("warning", "drop", "gap")]
    )
    return RotationPlan(
        targets,
        settings.interval,
        enabled,
        raw,
        held.targets,
        inner,
        valid,
        scores,
        entries.blocked,
        held.excluded,
        monitoring,
    )


def prepare_exit(time, deadline, held, request, restricted, step, minimum, capacity, policy):
    normal = policy.normal
    if (
        type(policy.accelerated_pace) is not int
        or policy.accelerated_pace < normal.pace
        or type(policy.final_hours) is not int
        or not 1 <= policy.final_hours <= normal.lead_hours
    ):
        raise ValueError("退出加速参数无效")
    base = exit_targets(time, deadline, held, request, restricted, step, minimum, capacity, normal)
    if base.remaining_hours > policy.final_hours:
        return base, np.zeros_like(restricted)
    # 重新按原请求检查成交能力，已有的限制本身不触发加速。
    strict = replace(normal, pace=policy.accelerated_pace)
    alarm = exit_targets(
        time, deadline, held, request, np.zeros_like(restricted), step, minimum, capacity, strict
    )
    locked = alarm.restricted | base.restricted
    target = np.where(alarm.restricted, alarm.target, base.target)
    return replace(
        base, target=target, restricted=locked, newly_restricted=locked & ~restricted
    ), alarm.restricted


def guarded_amounts(
    time, deadline, held, request, restricted, step, minimum, capacity, price, budget, signal, policy, rule
):
    pending, warning = prepare_exit(
        time, deadline, held, request, restricted, step, minimum, capacity, policy
    )
    actual = limit_short(held, pending.target, price, step, minimum, budget, signal, rule)
    return QuantityPlan(actual, pending, warning, abs(pending.target - actual) > step * 1.0e-7)
