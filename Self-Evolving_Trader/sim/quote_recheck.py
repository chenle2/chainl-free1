from __future__ import annotations

import math
from collections import defaultdict
from contextlib import closing

from .basket import readonly
from .feedback import require
from .public_marks import settle


def book_window(database, names, start, end):
    require(bool(names) and start < end, "报价范围无效")
    with closing(readonly(database)) as db:
        return [
            [name, *row]
            for name in sorted(names)
            for row in db.execute(
                "SELECT ts,book_ms,bid,ask,bid_qty,ask_qty FROM quotes WHERE symbol=? AND ts>=? AND ts<? ORDER BY ts",
                (name, start, end),
            )
        ]


def common_books(rows, orders, start, end, age_ms):
    by_time = defaultdict(dict)
    for name, saved, event, bid, ask, bid_size, ask_size in rows:
        if name not in orders or not start <= saved < end:
            continue
        if not isinstance(event, int) or not start <= event <= saved or saved - event > age_ms:
            continue
        if any(v is None or not 0 < v < math.inf for v in (bid, ask, bid_size, ask_size)) or bid >= ask:
            continue
        order = orders[name]
        amount = float(order["qty"])
        depth = bid_size if int(order["side"]) == 1 else ask_size
        if depth < amount:
            continue
        require(name not in by_time[saved], "同币同一时点重复记录")
        by_time[saved][name] = {
            "received": saved,
            "event": event,
            "timely": True,
            "multiple": depth / amount,
            "book": {"bids": [[bid, bid_size]], "asks": [[ask, ask_size]]},
        }
    return [(ts, by_time[ts]) for ts in sorted(by_time) if set(by_time[ts]) == set(orders)]


def replay(orders, markets, quote_rows, due, spec, age_ms):
    start = orders["start"]
    universe = {}
    for wallet in orders["accounts"].values():
        for trade in wallet["trades"]:
            name = trade["symbol"]
            require(universe.setdefault(name, trade) == trade, "账户间开仓依据不一致")
    require(due > start and set(markets) == set(universe), "历史价格覆盖不符")
    books = common_books(quote_rows, universe, due * 1000, (due + spec["采集秒数"]) * 1000, age_ms)
    observations = []
    for ts, visible in books:
        wallets = {}
        elapsed = (ts - start * 1000) / 3600000
        for name, account in orders["accounts"].items():
            outcome = settle(account, start, markets, visible, spec)
            require(outcome["valid"], "首分钟触发顺序不明")
            wallets[name] = {k: outcome[k] for k in ("net", "gross", "fee", "funding")}
            wallets[name]["perHour"] = outcome["net"] / elapsed
            wallets[name]["legs"] = {
                s: {"net": v["net"], "exit": v["exits"][-1]["reason"]} for s, v in outcome["legs"].items()
            }
        base = wallets["原版"]["net"]
        for wallet in wallets.values():
            wallet["delta"] = wallet["net"] - base
        observations.append(
            {
                "time": ts,
                "hours": elapsed,
                "delayMs": ts - due * 1000,
                "minDepthMultiple": min(x["multiple"] for x in visible.values()),
                "maxAgeMs": max(ts - x["event"] for x in visible.values()),
                "accounts": wallets,
            }
        )
    intervals = {}
    for name in orders["accounts"]:
        if observations:
            seq = [row["accounts"][name] for row in observations]
            intervals[name] = {k: [min(r[k] for r in seq), max(r[k] for r in seq)] for k in ("net", "delta")}
    return {
        "start": start,
        "due": due,
        "matched": len(observations),
        "diagnostic": True,
        "accepted": False,
        "first": observations[0] if observations else None,
        "fivefold": next((row for row in observations if row["minDepthMultiple"] >= 5), None),
        "sensitivity": intervals,
        "observations": observations,
    }
