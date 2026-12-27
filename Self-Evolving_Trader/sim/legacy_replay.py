from __future__ import annotations

from dataclasses import dataclass
import math

from numba import njit
import numpy as np

from . import overlay
from .adaptive import indicators
from .continuation import alternatives
from .signals import changes, targets, volatility
from .sizing import sizes
from .walk_forward import signals


@dataclass(frozen=True)
class HourlyPlan:
    primary: np.ndarray
    alternate: np.ndarray
    limits: np.ndarray
    trigger: np.ndarray
    parameters: tuple


def prepare(panel, model, first, lag):
    cutoff = np.arange(first, len(panel.time)) - 1 - lag
    spec = model["spec"]
    n = len(panel.symbols)
    if lag < 1 or cutoff[0] < 336 or tuple(spec["symbols"]) != panel.symbols:
        raise ValueError("逐时策略的预热时间或合约顺序有误")
    regular = targets(panel, spec)
    other = regular
    active = np.zeros(len(panel.time), dtype=bool)
    instant = np.zeros(len(panel.time), dtype=bool)
    trigger = 0
    goal = 0.0
    maker = 0.0
    turn = 1
    band = 0.0
    sizing = "sizing" in model
    if "overlay" in model:
        control = model["overlay"]
        regular, gate = overlay.decision(overlay.indications(panel, spec), control)
        goal = float(control["goal"])
        maker = float(control["maker_bps"])
        active = gate.ravel().astype(bool)
    if "continuation" in model:
        rule = model["continuation"]
        other = alternatives(panel, model)[rule["style"]]
        if rule["trigger"] != "breadth":
            raise ValueError("逐时回放只接受明确的市场宽度触发")
        change = panel.close[1:] / panel.close[:-1] - 1.0
        width = np.maximum((change > 0).sum(1), (change < 0).sum(1))
        instant[1:] = (width >= rule["threshold"]) & (abs(np.median(change, axis=1)) >= rule["min_move"])
        trigger = 1
        goal = float(rule["net_bps"])
        maker = float(rule["maker_bps"])
    if sizing:
        cfg = model["sizing"]
        signal = signals(panel, indicators(panel), spec["members"])
        risk = volatility(changes(np.log(panel.close), 1), 96)
        regular = sizes(signal, risk, cfg["hedge"], cfg["vol"], cfg["bias"])
        turn, band = cfg["turn"], cfg["threshold"]
    return HourlyPlan(
        regular[cutoff].astype(float) / n,
        other[cutoff].astype(float) / n,
        active[cutoff],
        instant[first - 1 : -1],
        (trigger, goal, maker, sizing, turn, band),
    )


@njit(cache=True)
def trade_path(
    clock,
    opening,
    closing,
    funding,
    ticks,
    steps,
    minimum,
    notional,
    high,
    low,
    regular,
    alternate,
    gates,
    triggers,
    params,
    spread,
    slip,
    fee,
    capital,
):
    continuation, goal, maker, sizing, turn, band = params
    times, count = closing.shape
    quantity = np.zeros(count)
    planned = np.zeros(count)
    reserve = np.zeros(count)
    result = np.zeros(times)
    units = np.zeros((times, count))
    expense = np.zeros(times)
    paid = np.zeros(times)
    fills = np.zeros(times)
    gross = np.zeros(times)
    available = capital
    per_leg = capital / count
    active = False
    was_active = False
    profitable = 0
    for i in range(times):
        stamp = clock[i]
        prior = available
        gain = 0.0
        use_hedge = continuation == 1 and i > 0 and (triggers[i] or (active and profitable >= 18))
        was_active = active
        active = use_hedge
        profitable = 0
        allow_exit = use_hedge or gates[i]
        for j in range(count):
            q = quantity[j]
            price = opening[i, j]
            last = closing[i, j]
            tick = ticks[i, j]
            previous = closing[i - 1, j] if i else price
            intent = alternate[i, j] if use_hedge else regular[i, j]
            target = intent * capital
            size = math.floor(abs(target) / price / steps[j] + 1.0e-9) * steps[j]
            change = (
                math.copysign(size, target) if size >= minimum[j] and size * price >= notional[j] else 0.0
            )
            cost = 0.0
            debit = q * funding[i, j]
            paid[i] += debit
            if sizing and not use_hedge:
                due = (stamp // 3600) % turn == 0
                restore = was_active
                adjust = (
                    abs(change - q) * price >= band * per_leg
                    or change * q < 0
                    or abs(q) * price > 1.2 * per_leg
                )
                if not restore and not (due and adjust):
                    change = q
            elif q * intent > 0 and (use_hedge or abs(intent - planned[j]) < 1.0e-10):
                if not (continuation == 1 and stamp % 86400 == 0 and abs(q) * price > 1.2 * per_leg):
                    change = q
            trade = abs(change - q)
            if trade < minimum[j] - 1.0e-8 * steps[j] or (change != 0.0 and trade * price < notional[j]):
                change = q
                trade = 0.0
            if trade > 1.0e-10:
                cost = trade * price * ((slip + fee) / 1.0e4 + 0.5 * max(tick / price, spread / 1.0e4))
                expense[i] += cost
                fills[i] += 1
            start = q * (price - previous) + reserve[j] - cost - debit
            sold = False
            execution = last
            if allow_exit and change != 0.0:
                if use_hedge:
                    basis = (per_leg * goal / 1.0e4 - start + change * price) / (
                        change - abs(change) * maker / 1.0e4
                    )
                    target_price = max(price + tick, basis) if change > 0 else min(price - tick, basis)
                else:
                    target_price = price * (1.0 + math.copysign(goal, change) / 1.0e4)
                level = tick * (
                    math.ceil(target_price / tick) if change > 0 else math.floor(target_price / tick)
                )
                sold = high[i, j] >= level + tick * 0.999 if change > 0 else low[i, j] <= level - tick * 0.999
                if sold:
                    execution = level
                    maker_fee = abs(change) * execution * maker / 1.0e4
                    expense[i] += maker_fee
                    fills[i] += 1
                    start -= maker_fee
            quantity[j] = 0.0 if sold else change
            units[i, j] = quantity[j]
            planned[j] = intent
            gross[i] += abs(quantity[j]) * last
            reserve[j] = (
                abs(quantity[j]) * last * ((slip + fee) / 1.0e4 + 0.5 * max(tick / last, spread / 1.0e4))
            )
            leg = start + change * (execution - price) - reserve[j]
            gain += leg
            profitable += int(leg > 1.0e-9)
        available = prior + gain
        if available <= 0.0:
            result[i] = -prior
            break
        result[i] = gain
    expense[-1] += reserve.sum()
    return result, expense, paid, fills, gross, units
