from __future__ import annotations
from pathlib import Path
import math
import sys
import time
from sim.attribution import midpoint
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sizing_forward import OPEN, BOOK, DEST, OUT, records
from paired_live import ROOT

KEY = "32a07e70692e98987ea6f7b6141aa13b1a4909b607a04d6d081173744a2b1c76"
SPEC = OUT / "gain-concentration.json"
DESK = BOOK.parent / "forward-desk"
DIR = DESK / "winner-reduction"
FILE = DIR / "plans.json"
PRIOR = 1798362000
TARGET = 1798365600
HOUR = 3600


def facts(t):
    for segment, directory, details, overview, assets in (
        ("limits", DEST / str(t), "outcome.json", "accounts.csv", "contribution.csv"),
        ("sides", ROOT / f"{OPEN}-{t}", "evidence.json", "summary.csv", "coins.csv"),
    ):
        src = directory / details
        book = read(src)
        assert all(digest(directory / f) == h for f, h in book["files"].items())
        summary = records(directory / overview)
        assert len(summary) == (6 if segment == "limits" else 13)
        orders = records(directory / "orders.csv")
        origin = records(directory / assets)
        for item in summary:
            idx = item[0]
            income = {r[1]: float(r[2]) for r in origin if r[0] == idx}
            placed = [r for r in orders if r[0] == idx and int(r[2]) < PRIOR * 1000]
            assert len(income) == 20 and abs(math.fsum(income.values()) - float(item[3])) < 1.0e-6
            lots = {r[1]: float(r[3]) for r in placed}
            assert len(lots) == len(placed)
            yield segment, idx, src, lots, income, float(item[3])


def reduce_set(symbols, value, quantities, prices, rules):
    gross = math.fsum(abs(quantities[k]) * prices[k] for k in symbols)
    if value <= 0:
        return {}
    assert gross + 1.0e-7 >= value > 0
    result = {}
    for s in symbols:
        q = quantities[s]
        spec = rules[s]
        target = abs(q) * min(1.0, value / gross)
        shrink = round(math.floor(target / spec["step"] + 1.0e-8) * spec["step"], 12)
        if shrink + 1.0e-9 < spec["minimum"]:
            continue
        left = round(abs(q) - shrink, 12)
        assert left >= -1.0e-8
        result[s] = math.copysign(left, q) if left >= spec["minimum"] else 0.0
    return result


def suggestion(q, income, net, prices, rules):
    leader = max(income, key=income.get)
    best = income[leader]
    up = [s for s, u in q.items() if u > 0]
    down = [s for s, u in q.items() if u < 0]
    exposure = math.fsum(q[s] * prices[s] for s in q)
    shorts = -math.fsum(q[s] * prices[s] for s in down)
    amount = max(0.0, q.get(leader, 0.0) * prices[leader] * 0.5)
    eligible = net > 1.0e-7 and best > net + 1.0e-7 and amount > 0.0 and shorts >= amount
    orders = [{} for _ in range(6)]
    if eligible:
        single = reduce_set([leader], amount, q, prices, rules)
        long = reduce_set(up, amount, q, prices, rules)
        cover = reduce_set(down, amount, q, prices, rules)
        orders = [{}, single, long, single | cover, long | cover, cover]
    return dict(
        leader=leader,
        net=net,
        contribution=best,
        remainder=net - best,
        initial=q,
        exposure=exposure,
        amount=amount,
        eligible=eligible,
        plans=orders,
    )


def prepare():
    assert digest(SPEC) == KEY
    data = read(SPEC)
    design = data["design"]
    assert (
        design["decision"] == TARGET
        and design["known"] == PRIOR
        and design["focus"] == 3
        and design["reference"] == 4
    )
    assert all(digest(Path(k)) == h for k, h in data["sources"].items())
    market = read(BOOK / f"events/{PRIOR}/market.json")
    assert market["boundary"] == PRIOR
    levels = {s: midpoint(record) for s, record in market["before"].items()}
    rules = {s: e["rules"] for s, e in market["entries"].items()}
    assert max(r["E"] for r in market["before"].values()) < PRIOR * 1000 < data["issued_ms"]
    assert max(r["time"] for r in market["entries"].values()) < data["issued_ms"]
    decisions = {}
    for group, idx, source, quantities, income, net in facts(PRIOR):
        assert str(source) in data["sources"] and set(income) == set(levels)
        name = group + "-" + idx
        decision = suggestion(quantities, income, net, levels, rules)
        decisions[name] = dict(group=group, index=int(idx), **decision)
    assert len(decisions) == 19 and decisions[design["main"]]["eligible"]
    return dict(
        known=PRIOR, at=TARGET, design=KEY, program=digest(Path(__file__)), prices=levels, books=decisions
    )


def verify():
    record = read(FILE)
    expected = prepare()
    assert all(record[k] == v for k, v in expected.items())
    assert read(SPEC)["issued_ms"] <= record["issued"] < TARGET * 1000
    return record


def launch(mode):
    assert mode in ("write", "read")
    if mode == "write" and not FILE.exists():
        planned = prepare()
        timestamp = time.time_ns() // 1000000
        assert timestamp < TARGET * 1000
        frozen(FILE, dict(**planned, issued=timestamp))
    plan = verify()
    cases = [(k, r["leader"], round(r["amount"], 2)) for k, r in plan["books"].items() if r["eligible"]]
    print(len(cases), cases)
    print(digest(FILE), (TARGET * 1000 - plan["issued"]) / 1000)
    print(plan["books"]["limits-4"]["plans"])


if __name__ == "__main__":
    launch(sys.argv[1])
