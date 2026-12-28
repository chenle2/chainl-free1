from __future__ import annotations
from pathlib import Path
import sys
import time
from sim.synchronized import collect, order_books, funding
from sim.group_ledger import read
from sim.regime_observation import digest
from sim.basket import utc
from pressure_restart_bars import ROOT, BASE, END, NAMES, collect as bars
from pressure_restart_signal import confirm


def record(source, t):
    assert BASE <= t <= END and t % 3600 == 0
    if t < END:
        plan, _, key = confirm(t, False)
    else:
        key = "terminal"
    place = ROOT / "events" / str(t)
    rows = {}

    def snapshot():
        rules = read(source / "quotes.json")["rules"]
        books = order_books(NAMES, t * 1000, (t + 90) * 1000, rules, rows)
        assert all((t + 5) * 1000 <= item["time"] < (t + 90) * 1000 for item in books.values())
        return dict(
            boundary=t,
            entries=books,
            plan=key,
            source=digest(Path(__file__)),
            received=time.time_ns() // 1000000,
        )

    depth = collect(place / "market.json", t + 5, t + 90, snapshot)
    assert depth["plan"] == key
    print("公开百档", utc(t), len(depth["entries"]), digest(place / "market.json"), flush=True)
    if t < END:
        item = collect(
            place / "funding.json", t + 100, t + 600, lambda: funding(source, NAMES, t, plan["due"])
        )
        assert sorted(r[0] for r in item["rows"]) == sorted(plan["due"])
        print("资金费核实", utc(t), len(item["rows"]), digest(place / "funding.json"), flush=True)
    bars(t)


if __name__ == "__main__":
    record(Path(sys.argv[1]), int(sys.argv[2]))
