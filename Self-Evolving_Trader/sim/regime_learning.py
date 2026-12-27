from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .market_state import STATES
from .regime_policy import RULES
from .regime_replay import predictors


VERSIONS = ("对照", "统一改动", "按市场状态调整", "按市场和持仓特征调整")
TREATMENTS = ("假设待查", "证据支持", "证据相反", "近期证据不足")
HOUR = 3600
WEEK = 7 * 24 * HOUR


@dataclass(frozen=True)
class Learning:
    months: int
    minimum_months: int
    embargo: int
    ridge: float
    minimum_blocks: int
    scale: float
    penalty: float
    minimum_days: int
    coefficient: float
    decay_days: float
    stress_weight: float
    lag_weight: float


@dataclass(frozen=True)
class Evidence:
    clock: np.ndarray
    hours: np.ndarray
    state: np.ndarray
    x: np.ndarray
    y: np.ndarray
    active: np.ndarray
    labels: tuple
    months: int
    end: int
    condition: np.ndarray


@dataclass(frozen=True)
class Posterior:
    name: str
    version: str
    at: int
    through: int
    start: int
    samples: int
    labels: tuple
    frequency: np.ndarray
    blocks: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    raw: np.ndarray
    error: np.ndarray
    pooled: np.ndarray
    conditional: np.ndarray
    beta: np.ndarray
    confidence: np.ndarray
    support: np.ndarray
    availability: np.ndarray
    moments: np.ndarray
    evidence: np.ndarray
    active: np.ndarray


def evidence(history, at, settings):
    if not history or len(history) < settings.minimum_months:
        return None
    selected = history[-settings.months :]
    identity = {(x.key, x.version, x.labels) for x in selected}
    if (
        len(identity) != 1
        or any(a.end != b.start for a, b in zip(selected, selected[1:]))
        or selected[-1].end > at
    ):
        raise ValueError("迭代训练历史不连续、版本不同或含未来月份")
    clock = np.concatenate([block.clock for block in selected])
    duration = np.concatenate([block.duration for block in selected])
    end = clock + duration * HOUR
    usable = end <= at - settings.embargo * HOUR
    if not usable.any():
        return None
    factors = np.vstack([block.factors for block in selected])[usable]
    reward = np.concatenate([block.reward for block in selected], axis=1)[:, usable]
    changed = np.vstack([block.changed for block in selected])[usable]
    state = np.concatenate([block.states for block in selected])[usable]
    weight = np.array(
        [1.0 - settings.stress_weight - settings.lag_weight, settings.stress_weight, settings.lag_weight]
    )
    if min(weight) < 0 or settings.embargo < 1 or not np.all(np.diff(clock) > 0) or np.any(duration <= 0):
        raise ValueError("历史窗口、时间隔离或扰动权重无效")
    delta = reward - reward[:, :, :1]
    target = np.einsum("c,cnk->nk", weight, delta)
    return Evidence(
        clock[usable],
        duration[usable],
        state,
        factors,
        target,
        changed,
        selected[0].labels,
        len(selected),
        int(end[usable].max()),
        delta,
    )


def summarize(outcomes, durations, cluster, weights):
    group, loc = np.unique(cluster, return_inverse=True)
    total = (durations * weights).sum()
    if total <= 0 or not len(group):
        return np.zeros(outcomes.shape[1]), np.full(outcomes.shape[1], np.inf), 0
    values = outcomes * weights[:, None]
    avg = values.sum(0) / total
    residual = (outcomes - avg * durations[:, None]) * weights[:, None]
    grouped = np.zeros((len(group), residual.shape[1]))
    np.add.at(grouped, loc, residual)
    se = np.sqrt(np.sum(grouped**2, axis=0) * len(group) / max(1, len(group) - 1)) / total
    return avg, se, len(group)


def fit(history, at, settings):
    data = evidence(history, at, settings)
    if data is None:
        return None
    first = history[-1]
    hours = data.hours
    count = len(data.clock)
    age = (at - data.clock) / (24 * HOUR)
    w = 2.0 ** (-age / settings.decay_days)
    group = data.clock // WEEK
    freq = np.zeros((len(STATES) + 1, len(RULES)), dtype=int)
    active = np.zeros_like(freq)
    support = np.zeros_like(freq, dtype=float)
    availability = np.zeros_like(freq, dtype=float)
    blocks = np.zeros(len(freq), dtype=int)
    raw = np.zeros_like(support)
    errors = np.zeros_like(support)
    moments = np.zeros((*support.shape, 3))
    status = np.zeros_like(freq)
    for index in range(len(freq)):
        selected = (data.state == index) if index < len(STATES) else np.ones(count, dtype=bool)
        blocks[index] = len(np.unique(group[selected]))
        if not blocks[index]:
            continue
        freq[index] = selected.sum()
        active[index] = data.active[selected].sum(0)
        support[index] = np.sum(data.active[selected] * hours[selected, None], axis=0)
        availability[index] = hours[selected].sum()
        raw[index], errors[index], _ = summarize(
            data.y[selected], hours[selected], group[selected], w[selected]
        )
        moments[index] = np.sum(data.condition[:, selected, :], axis=1).T / hours[selected].sum()
        valid = (blocks[index] >= settings.minimum_blocks) & (support[index] >= 24 * settings.minimum_days)
        status[index] = np.where(valid, 3, 0)
        status[index, valid & (raw[index] > 1.96 * errors[index]) & (moments[index].min(1) > 0)] = 1
        status[index, valid & (raw[index] < -1.96 * errors[index]) & (moments[index].max(1) < 0)] = 2
    if blocks[-1] < settings.minimum_blocks:
        return None
    eligible = (support[-1] >= settings.minimum_days * 24) & (active[-1] >= settings.minimum_blocks)
    eligible[0] = True
    pooled = raw[-1] - settings.penalty * errors[-1]
    pooled[~eligible] = -1.0e6
    power = support[:-1] / (support[:-1] + settings.scale * 24.0)
    power *= np.minimum(1.0, blocks[:-1, None] / settings.minimum_blocks)
    local = raw[:-1] - settings.penalty * errors[:-1]
    conditional = power * local + (1.0 - power) * pooled
    conditional[:, ~eligible] = -1.0e6
    weighted = hours * w
    center = np.average(data.x, axis=0, weights=weighted)
    scale = np.sqrt(np.average((data.x - center) ** 2, axis=0, weights=weighted))
    scale = np.where(scale > 1.0e-8, scale, 1.0)
    x = np.clip((data.x - center) / scale, -4.0, 4.0)
    residual = data.y - raw[-1] * hours[:, None]
    width = x.shape[1]
    gram = x.T @ (x * weighted[:, None])
    beta = np.linalg.solve(
        gram + np.eye(width) * settings.ridge * weighted.sum(), x.T @ (residual * w[:, None])
    )
    deviation = np.sqrt(np.maximum(np.average(residual**2 / hours[:, None], axis=0, weights=w), 0.0))
    beta[:, ~eligible] = 0.0
    return Posterior(
        first.key,
        first.version,
        at,
        data.end,
        int(data.clock[0]),
        count,
        data.labels,
        freq,
        blocks,
        center,
        scale,
        raw,
        errors,
        pooled,
        conditional,
        beta,
        deviation,
        support,
        availability,
        moments,
        status,
        active,
    )


def margins(fit, states, factors, labels, settings):
    if tuple(labels) != fit.labels or factors.shape != (len(states), len(labels)):
        raise ValueError("拟合时与应用时的市场特征不一致")
    z = np.clip((factors - fit.center) / fit.scale, -4.0, 4.0)
    base = np.broadcast_to(fit.pooled, (len(states), len(RULES)))
    scene = fit.conditional[states]
    effect = np.clip(z @ fit.beta, -fit.confidence, fit.confidence)
    conditioned = 0.5 * (scene + base) + settings.coefficient * effect
    return np.stack([base, scene, conditioned])


def dispatch(fit, context, target, settings, cost_floor):
    labels, factors = predictors(context, target.slots, target.proposals[0])
    if int(context.clock[target.slots[0]] + HOUR) < fit.through or fit.at > target.hours[0]:
        raise ValueError("训练结果晚于首次决策输入")
    states = context.regime[target.slots]
    rates = margins(fit, states, factors, labels, settings)
    scheduled = target.hours[target.indices]
    lengths = np.diff(np.r_[scheduled, target.hours[-1] + HOUR]) // HOUR
    chosen = np.zeros((len(VERSIONS), len(states)), dtype=np.int16)
    chosen[1] = int(np.argmax(fit.pooled))
    for mode in range(2, len(VERSIONS)):
        previous = int(np.argmax(rates[mode - 1, 0]))
        chosen[mode, 0] = previous
        for i in range(1, len(states)):
            expected = rates[mode - 1, i] * lengths[i]
            extra = abs(target.proposals[:, i, :] - target.proposals[previous, i, :]).sum(axis=1)
            if target.secondary is not None:
                alt = abs(target.secondary[:, i, :] - target.secondary[previous, i, :]).sum(axis=1)
                extra = np.maximum(extra, alt)
            best = int(np.argmax(expected - cost_floor * extra))
            chosen[mode, i] = best
            previous = best
    return chosen
