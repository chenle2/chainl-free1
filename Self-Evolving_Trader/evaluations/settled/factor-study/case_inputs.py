from pathlib import Path
from sim.basket import utc
from sim.regime_observation import current, digest
from sim.group_ledger import read, frozen
from sim.paper import funding_rates
from iteration_study import LOC, ROOT, LIVE
import sys


def snapshots(begin, stop):
    original = read(LOC / "hour-v1/model.json")["spec"]["symbols"]
    liquidity = read(LOC / "synchronized/trial.json")["symbols"]
    base = ROOT / "case-inputs"
    for when in range(begin, stop, 3600):
        target = base / f"{when}.json"
        if target.exists():
            assert read(target)["boundary"] == when
            continue
        supplied = next(
            (
                ROOT / n / str(when)
                for n in ("observations", "participant-inputs")
                if (ROOT / n / str(when) / "issued.json").exists()
            ),
            None,
        )
        if supplied and read(supplied / "issued.json").get("time") != when:
            supplied = None
        data = dict(
            price=current(LOC, when, original, None, 504), liquid=current(LOC, when, liquidity, supplied, 504)
        )
        frozen(target, dict(boundary=when, mode="历史重演", universes=data))
        print(utc(when), data["liquid"]["regime"], data["liquid"]["external"], flush=True)
    bar = base / "payments.json"
    grid = {}
    for tick in range(begin, stop + 3600, 3600):
        values = funding_rates(LOC, tick, tick + 60)
        grid[str(tick)] = [list(row) for row in values if row[0] in original + liquidity]
    frozen(bar, dict(first=begin, end=stop, paid=grid))
    print(len(grid), sum(len(v) for v in grid.values()), digest(bar))


snapshots(int(sys.argv[1]), int(sys.argv[2]))
