from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace

from .entry_memory import ACTIONS, EvidenceRule, advice, identifier, learn

RULE = EvidenceRule(0.5, 3, 5, 4)


def trajectory(order, bars, expiry, method, costs, ticks, distance):
    from .engine import (
        _entry_bar_exit,
        _exit_hit,
        _fill_pending,
        _final_R,
        entry_position,
    )

    if method == ACTIONS[-1]:
        return {"limit": order.entry, "filled": False, "net": 0.0, "reason": "放弃"}
    side = 1 if order.side == "buy" else -1
    count = expiry + 3 if method == ACTIONS[4] else expiry
    price = order.entry
    if method in ACTIONS[1:3]:
        price += side * distance[ACTIONS.index(method) - 1]
    position = None
    chosen = None
    for index, bar in enumerate(bars):
        if position is None:
            if index >= count:
                break
            if index and method == ACTIONS[3]:
                difference = max(0.0, side * (bars[index - 1]["close"] - price))
                remaining = max(0.0, distance[1] - abs(price - order.entry))
                price += side * min(remaining, difference / 2)
            if min(side * (price - order.sl), side * (order.tp1 - price)) <= 0:
                return {"limit": price, "filled": False, "net": None, "reason": "价格不符合保护条件"}
            chosen = replace(order, entry=price)
            if not _fill_pending(chosen, bar):
                continue
            position = entry_position(chosen, bar)
            if position is None:
                return {"limit": price, "filled": False, "net": 0.0, "reason": "跳空取消"}
            filled = int(bar["time"])
            closed, px, reason = _entry_bar_exit(position, chosen, bar, filled, use_ticks=ticks)
        else:
            closed, px, reason = _exit_hit(position, bar, int(bar["time"]), use_ticks=ticks)
        if closed:
            break
    if position is None:
        complete = len(bars) >= count
        return {
            "limit": price,
            "filled": False,
            "net": 0.0 if complete else None,
            "reason": "未成交" if complete else "延长期未结束",
        }
    if not closed:
        px, reason = float(bars[-1]["close"]), "观察期末估值"
    risk = position.initial_risk
    relative = _final_R(position, px, risk, reason) - costs.cost_R(position, px, risk)
    size = min(1.0, abs(order.entry - order.sl) / abs(chosen.entry - order.sl))
    return {
        "limit": price,
        "filled": True,
        "net": relative * risk * size,
        "reason": reason,
        "entry": position.entry,
        "exit": px,
        "quantityRatio": size,
        "fillTime": filled,
    }


def replay_limit(order, bars, expiry, interval, source_time, costs, use_ticks):
    if not bars or not 0 < expiry <= len(bars) or order.kind != "limit" or order.side not in ("buy", "sell"):
        return None
    risk = abs(order.entry - order.sl)
    if risk <= 0 or not math.isfinite(risk):
        return None
    origin = source_time + interval
    earlier = [int(bar["time"]) for bar in bars]
    if any(t != origin + i * interval for i, t in enumerate(earlier)):
        return None
    distance = (order.entry * 0.0002, order.entry * 0.0004)
    paths = {key: trajectory(order, bars, expiry, key, costs, use_ticks, distance) for key in ACTIONS}
    end = earlier[-1] + interval
    return {
        "risk": risk,
        "start": origin * 1000,
        "end": end * 1000,
        "known": end * 1000,
        "expiryBars": expiry,
        "paths": paths,
        "complete": all(p["net"] is not None and math.isfinite(p["net"]) for p in paths.values()),
        "shadowOnly": True,
        "accountCredit": 0.0,
    }


def card_index(pool, query, stamp):
    if stamp is None or any(not query.get(k) for k in ("source", "symbol", "interval")):
        return {}
    unique = {}
    owners = {}
    conflicts = set()
    for card in pool:
        stored = (card.get("counterfactual") or {}).get("entryReview")
        if (
            not card.get("card_id")
            or not stored
            or not stored.get("complete")
            or stored["known"] >= stamp * 1000
        ):
            continue
        ctx = card.get("market_context") or {}
        market = [ctx.get(k) or card.get(k) for k in ("source", "symbol", "interval")]
        if market != [query[k] for k in ("source", "symbol", "interval")]:
            continue
        side = card["decision"]["side"]
        if query.get("side") and query["side"] != side:
            continue
        costs = card.get("cost_bps") or {}
        if costs != (query.get("cost_bps") or {}):
            continue
        context = [*market, card["cycle"], side, "limit", costs]
        uid = identifier([context, stored["start"]])
        item = {**stored, "context": context, "id": uid}
        if unique.setdefault(uid, item) != item:
            conflicts.add(uid)
        owners[uid] = card
    cards, _ = learn([item for uid, item in unique.items() if uid not in conflicts], RULE)
    eligible = {}
    for item in cards:
        preference = advice(item)
        if preference is None:
            continue
        original = owners[item["id"]]
        result = deepcopy(original)
        result["entryEvidence"] = {
            k: item[k] for k in ("label", "support", "opposed", "totalR", "status", "available")
        }
        result["entryEvidence"]["method"] = preference
        eligible[original["card_id"]] = result
    return eligible
