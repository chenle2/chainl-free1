from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from .basket import load_panel, timestamp
from .engine import ExecutionCosts
from .group_ledger import read
from .legacy_replay import prepare, trade_path
from .loss_diagnostics import series
from .market_state import signals
from .minute_cache import load as minute_data
from .net_rate import from_frame
from .participant_weights import priorities
from .regime_policy import RULES, transform

PRICE = "price"
LIQUID = "liquid"
DIRECT = "ratio"


@dataclass(frozen=True)
class Strategy:
    key: str
    version: str
    group: str
    start: int
    phase: int
    model: dict
    delay: int
    cost: ExecutionCosts
    capital: float

    def lag(self):
        return 1 if self.group == PRICE else self.model["lag_hours"]


def registry(live, origin, synchronized):
    rows = {}
    for batch, folder in series(live, origin, synchronized):
        key = f"{batch}.{folder.name}"
        version = hashlib.sha256((folder / "model.json").read_bytes()).hexdigest()
        model = read(folder / "model.json")
        state = read(folder / "paper.json")
        if state["model"] != version or key in rows:
            raise ValueError("原策略配置与模拟记录不一致")
        trial = folder.parent / "trial.json"
        stamp = read(trial) if trial.exists() else {}
        kind = PRICE if model["spec"]["kind"] != "rate" else LIQUID
        if batch in ("disparity", "participation"):
            kind = DIRECT
        capital = model.get("capital", model["scenario"]["notional"] * len(model["spec"]["symbols"]))
        if capital != 10000 or len(model["spec"]["symbols"]) != 20:
            raise ValueError("研究只接受统一本金和相同数量的合约")
        first = state["first"]
        anchor = stamp.get("forecast_start", first)
        stride = 1 if kind == PRICE else model["spec"]["members"][0]["stride"]
        phase = ((anchor - timestamp(model["asof"])) // 3600) % stride if kind != PRICE else 0
        delay = stamp.get("delay", model.get("lag", 0))
        rows[key] = Strategy(
            key,
            version,
            kind,
            first,
            phase,
            model,
            delay,
            ExecutionCosts(**model["scenario"]["costs"]),
            float(capital),
        )
    return rows


def ratio_targets(view, observations, rule, first, lag):
    stride = rule["stride"]
    factor = rule["factor"]
    if factor not in ("inverse_account_ratio", "position_over_accounts", "top_position_over_global_accounts"):
        raise ValueError("未知账户多空比规则")
    paired = factor != "inverse_account_ratio"
    preference = rule.get("preference", 0.0)
    output = np.zeros_like(view.panel.close)
    previous = np.zeros(output.shape[1])
    for slot in range(first - 1 - lag, len(output), stride):
        large = observations[slot, :, 3]
        accounts = observations[slot, :, 4]
        valid = view.live[slot] & np.isfinite(accounts)
        if paired:
            valid &= np.isfinite(large)
        if valid.sum() < 16:
            previous = np.zeros_like(previous)
            continue
        if np.count_nonzero(previous[~valid]):
            previous = np.zeros_like(previous)
        a = np.exp(large[valid]) if paired else np.ones(valid.sum())
        output[slot, valid] = priorities(a, np.exp(accounts[valid]), paired, previous[valid], preference)
        previous = output[slot]
    return output, stride


@dataclass(frozen=True)
class Targets:
    hours: np.ndarray
    indices: np.ndarray
    slots: np.ndarray
    proposals: np.ndarray
    prepared: object
    secondary: np.ndarray | None
    stride: int
    lag: int
    first: int


@dataclass(frozen=True)
class PathResult:
    hourly: np.ndarray
    fee: float
    funding: float
    orders: int
    gross: float
    failure: int
    adverse: float


def allocate(month, context, observations, profile, lag):
    first = month.initial + profile.phase
    if profile.group == DIRECT:
        raw, stride = ratio_targets(month.view, observations, profile.model["spec"]["members"][0], first, lag)
    elif profile.group == LIQUID:
        raw, stride = month.plan(profile.key, profile.phase, lag)
    else:
        raise ValueError("逐时账户需使用独立的成交模拟")
    hours = month.view.panel.time[month.initial :]
    indices = np.arange(profile.phase, len(hours), stride)
    slots = indices + month.initial - 1 - lag
    group = transform(raw[slots], context, slots, 0.25)
    return Targets(hours, indices, slots, group, raw, None, stride, lag, first)


def choose(matrix, selectors):
    if np.isscalar(selectors):
        return matrix[int(selectors)]
    if selectors.shape != matrix.shape[1:2] or not np.issubdtype(selectors.dtype, np.integer):
        raise ValueError("改动序列与调仓时点不匹配")
    if np.any((selectors < 0) | (selectors >= len(RULES))):
        raise ValueError("未知的持仓改动")
    return matrix[selectors, np.arange(len(selectors))]


def settle_rate(month, target, profile, selectors, cost):
    weights = target.prepared.copy()
    weights[target.slots] = choose(target.proposals, selectors)
    delta, stats, adverse, at = month.settle(
        profile.key, profile.phase, target.lag, cost, profile.capital, (weights, target.stride)
    )
    if not np.isfinite(delta).all() or len(delta) != len(target.hours):
        raise ValueError("组合模拟收益序列异常")
    return PathResult(delta, float(stats[2]), float(stats[3]), int(stats[4]), float(stats[7]), at, adverse)


@dataclass(frozen=True)
class HourlyMarket:
    view: object
    context: object
    minute: dict
    first: int
    stop: int


def hours_market(source: Path, start, end, external):
    frame = load_panel(source, "1h", start - 40 * 86400, end)
    market = from_frame(frame, read(source / "quotes.json")["rules"])
    minute = minute_data(source / "execution.npz", frame.cut(start, end))
    information = external(frame)
    return HourlyMarket(market, signals(frame, information), minute, 40 * 24, len(frame.time))


def hourly_targets(market, profile, lag):
    p = market.view.panel
    start = market.first
    previous = prepare(p, profile.model, start, lag)
    indices = np.arange(len(p.time) - start)
    slots = indices + start - 1 - lag
    base = transform(previous.primary, market.context, slots, 1 / len(p.symbols))
    alternate = transform(previous.alternate, market.context, slots, 1 / len(p.symbols))
    return Targets(p.time[start:], indices, slots, base, previous, alternate, 1, lag, start)


def settle_hourly(market, target, profile, selectors, cost, delay):
    m = market.view
    p = m.panel
    start = target.first
    order = target.prepared
    openings = {
        0: p.open[start:],
        60: market.minute["minute"],
        180: market.minute["late"],
        300: market.minute["wide"],
    }
    ticks = np.broadcast_to(p.ticks, p.close.shape)[start:]
    path, fees, paid, fills, gross, quantity = trade_path(
        p.time[start:],
        openings[delay],
        p.close[start:],
        p.funding[start:],
        ticks,
        m.step,
        m.minimum,
        m.min_amount,
        market.minute["hi"],
        market.minute["lo"],
        choose(target.proposals, selectors),
        choose(target.secondary, selectors),
        order.limits,
        order.trigger,
        order.parameters,
        cost.spread,
        cost.slippage,
        cost.commission,
        profile.capital,
    )
    equity = profile.capital + path.cumsum()
    extremes = np.where(quantity < 0, p.high[start:], p.low[start:])
    adverse = np.min(equity + np.sum(quantity * (extremes - p.close[start:]), axis=1))
    failures = np.flatnonzero(equity <= 1.0e-7)
    if not np.isfinite(equity).all():
        raise ValueError("逐时模拟净值序列异常")
    return PathResult(
        path,
        float(fees.sum()),
        float(paid.sum()),
        int(fills.sum()),
        float(gross.sum()),
        int(failures[0]) if len(failures) else len(path),
        float(adverse),
    )
