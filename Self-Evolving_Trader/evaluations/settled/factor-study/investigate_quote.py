from rollover_matched import (
    PLAN,
    source,
    policy,
    STORE,
    DEST,
    layered,
    Pricing,
    trace_offset,
    controls,
    frozen,
)
from sim.group_ledger import read
from sim.basket import timestamp
from sim.regime_observation import digest
import math


def main():
    active = layered("yearroll3")
    name = PLAN["models"][0]
    roots, model, months, _, a, b = source(2026, False, name)
    target = policy(months, name, 0, 1)
    ref = controls(False)[name, "固定", 0]

    def replay(table):
        quotes = Pricing(table, model["scenario"]["costs"], 0, 20.0)
        ledger, orders, contrib = trace_offset(
            roots, dict(model, reinvest=False), a, b, target, None, quotes, 0
        )
        assert len(ledger) == 8592 and not quotes.missing
        return math.fsum(r[1] for r in ledger), quotes.records

    anchored, control = replay(active)
    assert abs(anchored - ref) < 1.0e-6
    merged = active.sources[0][1]
    output = []
    for key in ("yearroll2", "yearblend1"):
        files = []
        for kind in ("depth", "tape"):
            root = DEST / (key + "-" + kind) / (kind + "-check")
            for doc in sorted(root.glob("*.json")):
                if doc.stat().st_mtime >= timestamp("2026-12-26T22:25:12Z"):
                    continue
                merged.add(read(doc))
                files.append(doc)
        net, events = replay(merged)
        records = [(i, x, y) for i, (x, y) in enumerate(zip(control, events)) if x != y]
        delta = []
        if records:
            n, x, y = records[0]
            delta = [n, x, y]
        output.append(
            dict(
                set=key,
                files=len(files),
                before=anchored,
                after=net,
                discrepancy=net - anchored,
                count=len(records),
                first=delta,
            )
        )
        print(key, len(files), net, net - anchored, len(records), delta, flush=True)
    assert abs(net - 24261.629809366463) < 1.0e-6
    frozen(STORE / "quote-change.json", output)
    print(digest(STORE / "quote-change.json"))


if __name__ == "__main__":
    main()
