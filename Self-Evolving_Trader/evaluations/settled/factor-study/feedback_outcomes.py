from __future__ import annotations
import sys
from pathlib import Path
from pilot_arrival_ledger import Account, match, last_quotes, PRIMARY
from pilot_quote_revision import book_rows
from pilot_arrival_quotes import data
from sim.feedback import require
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from feedback_orders import replay, ROOT, START, KEY


def simulate(choice, first, quoted, delta):
    ledger = Account(0, 80.0, False, 80.0, delay=500, scale=2, orders=[], boundary_checks=[])
    ledger.orders.append(dict(time=START, issued=first))
    refusals = []
    books = {}
    for item in choice["orders"]:
        name = item["symbol"]
        if name not in quoted:
            refusals.append([name, "缺盘口"])
            continue
        entry = quoted[name]
        order, error = match(item, item["mult"], entry)
        if error:
            refusals.append([name, error])
            continue
        if order["risk"] > float(ledger.reserve()) or order["received"] >= (START + 60) * 1000:
            refusals.append([name, "剩余风险或时间不足"])
            continue
        books[name] = entry["book"]
        ledger.add(START, order)
    ledger.snapshot(START, books, None)
    all_sources = []
    for t in range(START + 900, START + delta + 1, 900):
        prices, book_ref = last_quotes(t)
        ledger.boundary(t)
        ledger.minutes(t)
        ledger.finalize(t, prices)
        all_sources.append([t, digest(PRIMARY / "minutes" / str(t) / "receipt.json"), book_ref])
    ledger.review(START + delta)
    level = ledger.curve[-1]
    settled = not ledger.issues and level["at"] == START + delta and (delta != 1800 or not ledger.positions)
    gain = level["net"] - 80.0 if settled else None
    fee = sum(v["fee"] for v in ledger.actions)
    carry = sum(v["paid"] for v in ledger.payments)
    return dict(
        name=choice["policy"],
        count=len(choice["orders"]),
        changed=None,
        net=gain,
        rate=gain * 3600.0 / delta if settled else None,
        gross=gain + fee + carry + level["reserve"] if settled else None,
        commission=fee,
        funding=-carry,
        exit=level["reserve"],
        opening=ledger.curve[0]["exposure"],
        risk=0.8 - float(choice["remaining"]),
        positions=list(ledger.positions),
        actions=ledger.actions,
        firstMinute=ledger.boundary_checks,
        skipped=choice["skipped"],
        failed=refusals,
        issues=ledger.issues,
        sources=all_sources,
    )


def evaluate(seconds, save):
    require(seconds in (900, 1800), "只复核十五和三十分钟")
    choices, price = replay()
    _, evidence = data(START)
    since = evidence["published"]
    quotes = book_rows(price["rows"], since, price["received"])
    results = [simulate(c, since, quotes, seconds) for c in choices]
    for i, item in enumerate(results):
        base = results[0]
        item["changed"] = item["actions"] != base["actions"]
        item["increment"] = item["net"] - base["net"] if None not in (item["net"], base["net"]) else None
        if not item["changed"] and item["increment"] is not None:
            require(abs(item["increment"]) < 1.0e-7, "相同动作被计入净增益")
        if i >= 3:
            item["againstFixed"] = (
                item["net"] - results[1]["net"] if None not in (item["net"], results[1]["net"]) else None
            )
    current = ROOT / f"grade-{seconds}.json"
    report = dict(
        plan=KEY,
        at=START,
        through=START + seconds,
        script=digest(Path(__file__)),
        rules=digest(ROOT / "decision.json"),
        intents=digest(ROOT / "sizing.json"),
        profiles=results,
    )
    if save:
        frozen(current, report)
    require(read(current) == report, "交易后跨设备核验未通过")
    print(seconds, [(r["name"], r["net"], r["increment"], r["changed"], r["positions"]) for r in results])
    return report


if __name__ == "__main__":
    evaluate(int(sys.argv[1]), True)
