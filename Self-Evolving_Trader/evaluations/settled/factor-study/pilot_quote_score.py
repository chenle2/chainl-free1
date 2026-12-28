from __future__ import annotations
from pathlib import Path
import sys
import math
from pilot_quote_revision import verify, SPEC, KEY, DEST
from pilot_arrival_ledger import Account, match, last_quotes, PRIMARY
from pilot_arrival_quotes import ROOT as FIRST
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.feedback import require
from pilot_realtime_tape import history
from pressure_forward_market import NAMES


def branches(at):
    d, quoted, cached = verify(at)
    first = read(FIRST / str(at) / "500.json")
    start = {
        r["symbol"]: r
        for r in first["rows"]
        if r["timely"]
        and r["event"] >= d["published"]
        and r["received"] < (at + 60) * 1000
        and r["received"] - r["opened"] <= 2500
        and -250 <= r["received"] - r["event"] <= 2500
    }
    return d, [
        ("原意向", d["original"], start, d["published"], first["opened"]),
        ("延后核对", d["late"], quoted, cached["start"], cached["start"] + SPEC["延迟"]),
        ("补核限价", d["retry"], quoted, cached["start"], cached["start"] + SPEC["延迟"]),
    ]


def follow(at, delta, branch):
    label, tickets, tape, when, first = branch
    ledger = Account(0, 80.0, False, 80.0, delay=500, scale=1, orders=[], boundary_checks=[])
    ledger.orders.append(dict(time=at, issued=when))
    rejected = []
    primary = {}
    for order in tickets:
        sym = order["symbol"]
        entry = tape.get(sym)
        if entry is None or entry["received"] >= (at + 60) * 1000:
            rejected.append([sym, "缺口或过期"])
            continue
        require(entry["opened"] >= first and entry["received"] >= when + 500, "报价时间在意向之前")
        if label != "原意向" and entry["opened"] - min(order["snapshot"], order["exchange"]) > SPEC["时效"]:
            rejected.append([sym, "重查后过期"])
            continue
        filled, reason = match(order, 1, entry)
        if reason:
            rejected.append([sym, reason])
            continue
        if float(ledger.reserve()) < filled["risk"]:
            rejected.append([sym, "剩余保护额度不足"])
            continue
        ledger.add(at, filled)
        primary[sym] = entry["book"]
    ledger.snapshot(at, primary, None)
    sources = []
    price_moves = {}
    for t in range(at + 900, at + delta + 1, 900):
        prices = history(t)
        for sym, row in ledger.positions.items():
            j = NAMES.index(sym)
            direction = 1.0 if row.qty > 0 else -1.0
            bars = prices["mark"][:, j, :]
            path = price_moves.setdefault(sym, dict(peak=0.0, trough=0.0, firstAdverse=None))
            for i, bar in enumerate(bars):
                best = direction * ((bar[1] if row.qty > 0 else bar[2]) / row.entry - 1.0)
                worst = direction * ((bar[2] if row.qty > 0 else bar[1]) / row.entry - 1.0)
                path["peak"] = max(path["peak"], float(best))
                path["trough"] = min(path["trough"], float(worst))
                if path["firstAdverse"] is None and worst <= -0.01:
                    path["firstAdverse"] = t - 900 + 60 * i
        ledger.boundary(t)
        ledger.minutes(t)
        market, receipt = last_quotes(t)
        sources.append([t, receipt, digest(PRIMARY / "minutes" / str(t) / "receipt.json")])
        ledger.snapshot(t, market, None)
    ledger.review(at + delta)
    count = sum(a["action"] == "开仓" for a in ledger.actions)
    first_level = ledger.curve[0]
    level = ledger.curve[-1]
    fee = sum(a["fee"] for a in ledger.actions)
    interest = sum(a["paid"] for a in ledger.payments)
    ready = not ledger.issues and level["at"] == at + delta
    profit = level["net"] - ledger.original if ready else None
    cost = level["reserve"] + fee + interest
    value = level["net"] - ledger.original + cost
    require(abs(value - cost - (level["net"] - 80.0)) < 1.0e-8, "账本成本不匹配")
    return dict(
        name=label,
        orders=len(tickets),
        ordersAt=when,
        step=delta,
        earliest=first,
        count=count,
        refused=rejected,
        initial=first_level["net"],
        nav=level["net"] if ready else None,
        net=profit,
        rate=profit * 3600 / delta if ready else None,
        mark=value,
        fees=fee,
        funding=-interest,
        reserve=level["reserve"],
        positions=sorted(ledger.positions),
        events=ledger.actions,
        firstMinute=ledger.boundary_checks,
        windowExtremes=price_moves,
        issues=ledger.issues,
        sources=sources,
    )


def score(at, delta, write):
    require(at in SPEC["时点"] and delta in SPEC["到期秒"] and at + delta <= 1798440300, "观察时点不符")
    original, steps = branches(at)
    estimates = [follow(at, delta, v) for v in steps]
    if all(r["net"] is not None for r in estimates):
        a, b, c = [r["net"] for r in estimates]
        timing = b - a
        choose = c - b
        require(math.isclose(timing + choose, c - a, abs_tol=1.0e-7), "执行增量不能重合")
    else:
        timing = choose = None
    file = DEST / str(at) / f"grade-{delta}.json"
    report = dict(
        plan=KEY,
        at=at,
        end=at + delta,
        script=digest(Path(__file__)),
        tape=digest(file.parent / "books.json"),
        offered=original["eligible"],
        prior=original["rejected"],
        timing=timing,
        restore=choose,
        profiles=estimates,
    )
    if write:
        frozen(file, report)
    require(read(file) == report, "复算后有差异")
    print(
        "重查归因",
        at,
        delta,
        [(r["name"], r["count"], r["net"], r["fees"], r["reserve"]) for r in estimates],
        timing,
        choose,
    )
    return report


if __name__ == "__main__":
    score(int(sys.argv[1]), int(sys.argv[2]), True)
