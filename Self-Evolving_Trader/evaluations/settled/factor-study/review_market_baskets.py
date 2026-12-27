from pathlib import Path
import math, sys
from statistics import mean
from sim.basket import utc
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.attribution import midpoint
from sim.reconcile import recompute

root = Path("evaluations/live/forward")
home = root.parent / "forward-desk/theses"
start = 1798336800
key = "9f8e3426cc34c06fda87ca862d6657f217f5a358097b804bb04c8c2361efdba7"


def appraise(hours):
    file = home / f"{start}.json"
    assert digest(file) == key
    data = read(file)
    until = start + 3600 * hours
    assert hours in data["clock"] and read(root / "status.json")["through"] >= until
    assert data["issued"] < start * 1000 and digest(root / "trial.json") == data["trial"]
    decision = read(root / "events" / str(start) / "decision.json")
    targets = decision["targets"][data["primary"]]["weights"]
    assert sorted(k for k, w in targets.items() if w > 0) == sorted(data["long"])
    assert sorted(k for k, w in targets.items() if w < 0) == sorted(data["short"])
    assert all(abs(v) in (0, 0.125) for v in targets.values())
    opening = read(root / "depth" / f"{start}.json")
    end = read(root / "depth" / f"{until}.json")
    moves = {k: midpoint(end[k]) / midpoint(opening[k]) - 1 for k in targets}
    longs = mean(moves[k] for k in data["long"])
    shorts = mean(moves[k] for k in data["short"])
    estimates = {"cash": 0.0}
    funding = {}
    commissions = {}
    for uid in [data["primary"], *data["alternatives"]]:
        trade = recompute(root, uid)
        assert not trade["invalid"] and trade["valid"] >= hours
        estimates[uid] = math.fsum(trade["hourly_net"][:hours])
        state = read(root / uid / "paper.json")
        funding[uid] = math.fsum(
            math.fsum(r["amounts"].values()) for r in state["charges"] if r["time"] < until
        )
        commissions[uid] = math.fsum(o["fee"] for o in state["trades"] if o["ts"] < until * 1000)
    name = home / f"reply-{start}-{hours}.json"
    frozen(
        name,
        dict(
            prior=key,
            until=until,
            hours=hours,
            returns=moves,
            basket=mean(moves.values()),
            long=longs,
            short=shorts,
            difference=longs - shorts,
            supports=longs > shorts,
            profitable=estimates[data["primary"]] > 0,
            values=estimates,
            funding=funding,
            fees=commissions,
        ),
    )
    print(utc(until), hours, longs, shorts, longs - shorts, estimates, digest(name))


if __name__ == "__main__":
    appraise(int(sys.argv[1]))
