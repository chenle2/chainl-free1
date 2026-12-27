from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from .attribution import account, exit_value, midpoint
from .basket import utc
from .book_receipt import read as order_receipt
from .group_ledger import read
from .paper import closing_books
from .valuation_intervals import intervals


HOUR = 3600
CAUSES = {
    "direction": "市场方向",
    "selection": "选币",
    "size": "仓位分配",
    "timing": "成交时点",
    "spread": "价差与滑点",
    "implementation": "成交价差与时点合计",
    "fee": "手续费",
    "funding": "资金费",
    "reserve": "预计平仓成本变化",
}


def equal_move(names, quantity, first, last):
    exposure = np.array([quantity[k] * first[k] for k in names])
    moves = np.array([last[k] / first[k] - 1.0 for k in names])
    broad = math.fsum(exposure) * math.fsum(moves) / len(names)
    actual = math.fsum(exposure * moves)
    same_names = 0.0
    for sign in (1, -1):
        mask = exposure * sign > 1.0e-8
        if mask.any():
            same_names += math.fsum(exposure[mask]) * math.fsum(moves[mask]) / int(mask.sum())
    return np.array([broad, same_names - broad, actual - same_names])


def signed_parts(market, fee, funding, reserve, timing, spread, combined):
    direction, selection, size = market.tolist()
    return dict(
        direction=direction,
        selection=selection,
        size=size,
        timing=timing,
        spread=spread,
        implementation=combined,
        fee=-fee,
        funding=-funding,
        reserve=-reserve,
    )


def primary(terms, net):
    if net >= -1.0e-9:
        return ""
    losses = {k: v for k, v in terms.items() if v is not None and v < 0}
    if not losses:
        raise ValueError("亏损时段缺少负贡献")
    return min(losses, key=losses.get)


def objective(prices, first, hours, names):
    last = first + hours * HOUR
    if not prices or prices["first"] > first or last > prices["stop"]:
        return None
    if sorted(names) != sorted(prices["symbols"]):
        return None
    paid = defaultdict(float)
    for symbol, ms, rate, mark in prices["payments"]:
        stamp = ms // 3600000 * HOUR
        if first < stamp <= last:
            paid[symbol] += rate * (mark or prices["open"][symbol][str(stamp)])
    changes = []
    for name in names:
        quotes = prices["open"][name]
        start = quotes[str(first)]
        pct = (quotes[str(last)] - start - paid[name]) / start
        changes.append(max(-0.95, min(0.95, pct)))
    return math.fsum(changes) / len(names)


def interpret(model, active, prices, names, end):
    setup = model.get("market_cycle")
    fit = model.get("direction")
    spec = model["spec"]
    member = (spec.get("members") or [{}])[0]
    code = active.get("allocation") or {}
    direction = None
    horizon = None
    score = None
    observed = None
    barrier = None
    if fit:
        horizon = fit["config"]["horizon"]
        score = code["direction_score"]
        barrier = fit["threshold"]
        observed = objective(prices, active["boundary"], horizon, names)
        if observed is not None and active["boundary"] + horizon * HOUR <= end:
            direction = "一致" if np.sign(score) == np.sign(observed) else "相反"
        else:
            observed = None
            direction = "等待到期"
    if setup:
        scene = "下跌阶段" if code.get("weak") else "常规阶段"
    elif member.get("mode") == "short" or (member.get("base") == "ridge" and member.get("regime") == "all"):
        scene = "固定空头"
    elif member.get("mode") == "long":
        scene = "固定多头"
    elif member.get("mode") == "both":
        scene = "多空选币"
    elif spec.get("kind") == "rule":
        scene = "趋势规则"
    else:
        scene = "组合信号"
    return dict(
        scene=scene,
        signal_at=active["boundary"],
        cutoff=active["input_end"],
        score=score,
        horizon=horizon,
        threshold=barrier,
        direction_grade=direction,
        target_move=observed,
        long_switch=code.get("direction_long") if fit else None,
        recovery=code.get("recovery") if "market_recovery" in model else None,
        restricted=code.get("restricted", []),
        cycle=setup["check"] if setup else None,
    )


def adjust_positions(names, inventory, deals):
    end = inventory.copy()
    for trade in deals:
        end[trade["symbol"]] += trade["quantity"]
    return {k: (0.0 if abs(end[k]) < 1.0e-10 else end[k]) for k in names}


def unchanged_result(before, after, inventory, prices, funding):
    result = -funding
    for symbol, units in inventory.items():
        x, initial = exit_value(units, before, symbol, prices)
        y, final = exit_value(units, after, symbol, prices)
        result += y - final - x + initial
    return result


@lru_cache(maxsize=256)
def books(root, stamp):
    return closing_books(root, stamp)


@lru_cache(maxsize=256)
def entry_set(root, stamp):
    directory = root / "events" / str(stamp)
    if not (directory / "market.json").is_file():
        return None
    entry = read(directory / "market.json")
    if entry["boundary"] != stamp:
        raise ValueError("盘口日期与决策不一致")
    return entry["entries"]


def market_terms(folder, names, old, current, deals, before, after, when, until, booked):
    first = {k: midpoint(before[k]) for k in names}
    last = {k: midpoint(after[k]) for k in names}
    shared = entry_set(folder.parent, when)
    timestamps = []
    if shared and until - when == HOUR:
        middle = {k: midpoint(shared[k]["book"]) for k in names}
        for deal in deals:
            matched = shared[deal["symbol"]]
            if deal["ts"] != matched["time"]:
                raise ValueError("共享盘口与成交不对应")
            timestamps.append((matched["time"] - matched["book"]["E"]) * 0.001)
        changes = equal_move(names, old, first, middle) + equal_move(names, current, middle, last)
        timing = None
        spread = -booked.spread
        together = None
        method = "共享调仓盘口"
    else:
        changes = equal_move(names, current, first, last)
        timing = 0.0
        for item in deals:
            if not item.get("book_sha256"):
                continue
            receipt = order_receipt(folder, item["ts"] // 3600000 * 3600, item)
            key = item["symbol"]
            timing -= item["quantity"] * (midpoint(receipt["book"]) - first[key])
            timestamps.append((receipt["time"] - receipt["book"]["E"]) * 0.001)
        if booked.missing:
            timing = spread = None
            together = -math.fsum((r["price"] - first[r["symbol"]]) * r["quantity"] for r in deals)
            method = "期初中间价，成交时点与价差合计"
        else:
            spread = -booked.spread
            together = None
            method = "期初中间价"
    terms = signed_parts(changes, booked.fee, booked.funding, booked.reserve, timing, spread, together)
    reconstructed = math.fsum(x for x in terms.values() if x is not None)
    if not math.isclose(reconstructed, booked.net, abs_tol=1.0e-6):
        raise ValueError(f"{folder.name} 收益分项与账本差异 {reconstructed - booked.net}")
    pct = [last[s] / first[s] - 1.0 for s in names]
    notional = {s: current[s] * first[s] for s in names}
    gross = math.fsum(abs(v) for v in notional.values())
    largest = max(abs(v) for v in notional.values()) / gross if gross else 0.0
    return dict(
        parts=terms,
        universe=math.fsum(pct) / len(names),
        up=sum(v > 0 for v in pct),
        gross=gross,
        signed=math.fsum(notional.values()),
        method=method,
        max_share=largest,
        book_age=max(timestamps, default=None),
        unmatched=booked.missing,
    )


def is_update(signal):
    position = signal.get("allocation") or {}
    return position.get("scheduled", position.get("due", True))


def cycle(folder: Path, prices):
    state = read(folder / "paper.json")
    model = read(folder / "model.json")
    names = list(state["positions"])
    if not state["hours"]:
        return []
    close = state["hours"][-1]["end"]
    spans = intervals(folder, state, state["first"], close)
    signals = {f["boundary"]: f for f in state["forecasts"]}
    trial = folder.parent / "trial.json"
    delay = read(trial)["delay"] if trial.is_file() else model.get("lag", 0)
    causes = state.get("valuation_sources", {})
    result = []
    open_qty = dict.fromkeys(names, 0.0)
    last_action = None
    for span in spans:
        left, right = span["start"], span["end"]
        prior = signals[left]
        missed = [int(k) for k, v in causes.items() if left <= int(k) < right and v["missed_rebalance"]]
        updated = is_update(prior)
        if (updated and not missed) or last_action is None:
            last_action = prior
        if last_action["issued"] >= left or last_action["input_end"] > last_action["issued"]:
            raise ValueError("时点之后的决策不得参与归因")
        observations = interpret(model, last_action, prices, names, close)
        initial = books(folder.parent, left)
        ending = books(folder.parent, right)
        if set(names) - set(initial) or set(names) - set(ending):
            raise ValueError(f"{folder.name} {utc(left)} 缺少同组市场中间价")
        deals = [v for v in state["trades"] if left * 1000 <= v["ts"] < right * 1000]
        amounts = adjust_positions(names, open_qty, deals)
        effects, total = account(folder, state, left, right, initial, ending)
        columns = market_terms(folder, names, open_qty, amounts, deals, initial, ending, left, right, total)
        terms = columns["parts"]
        net = total.net
        strongest = primary(terms, net)
        if abs(math.fsum(span["pnl"].values()) - net) > 1.0e-6:
            raise ValueError("期间净收益不一致")
        holds = None
        if right - left == HOUR or not deals:
            holds = unchanged_result(initial, ending, open_qty, state["scenario"]["costs"], total.funding)
            if not deals and abs(holds - net) > 1.0e-6:
                raise ValueError("未成交时继续持有与实际损益不符")
        stamps = []
        for deal in deals:
            tick = deal["ts"] // 3600000 * 3600
            if not deal.get("passive"):
                scheduled = signals[tick].get("lag", delay)
                stamps.append((deal["ts"] - tick * 1000) * 0.001 - scheduled)
        worst = min(effects, key=lambda name: effects[name].net)
        sources = [
            int(t)
            for t, info in causes.items()
            if (left <= int(t) < right or int(t) == right) and info["synchronized"]
        ]
        if span.get("combined"):
            action = "两小时合计"
        elif missed:
            action = "跳过调仓"
        elif deals:
            action = "执行调仓" if updated else "盘中成交"
        elif updated:
            action = "到期未换仓"
        else:
            action = "延续持仓"
        proposal = prior.get("allocation") or {}
        prices_before = math.fsum(terms[k] for k in ("direction", "selection", "size"))
        costs = net - prices_before
        row = dict(
            start=left,
            end=right,
            net=net,
            action=action,
            skipped=bool(missed),
            trades=len(deals),
            combined=bool(span.get("combined")),
            origin=sorted(set(sources)),
            lead_seconds=left - prior["issued"],
            configured_delay=prior.get("lag", delay),
            fill_offset=max(stamps, default=None),
            requested=proposal.get("scheduled"),
            worst=worst if effects[worst].net < 0 else None,
            worst_net=min(0.0, effects[worst].net),
            driver=strongest,
            driver_text=CAUSES.get(strongest, ""),
            gross_return=prices_before,
            cost_effect=costs,
            cost_flip=net < 0 and prices_before >= 0,
            hold_net=holds,
            rebalance_edge=net - holds if holds is not None else None,
            symbols={k: v.net for k, v in effects.items()},
            **columns,
            **observations,
        )
        result.append(row)
        open_qty = amounts
    return result
