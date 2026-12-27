from pathlib import Path
import sys, math
from sim.group_ledger import read, frozen
from sim.trader_outcomes import outcomes, prices_at, adjust
from sim.trader_view import known_positions, checksum
from sim.regime_observation import digest
from copy import deepcopy

L = Path("evaluations/live")
R = Path("evaluations/settled/factor-study")
F = R / "iteration/activity"


def analyze(origin, aligned, through):
    t = 1798311600
    assert t + 3600 <= through <= t + 21600
    uid = "original.ridge-short"
    p = L / f"proposals/{t}.json"
    evidence = read(p)
    q = read(L / f"case-audits/{t}.json")
    market = read(L / f"regimes/{t}.json")
    assert (
        q["snapshot"] == digest(p) and q["verified_ms"] < t * 1000 and checksum(market) == evidence["source"]
    )
    packet = deepcopy(evidence["plans"][uid])
    assert packet["choice"] == "scheduled" and packet["scene"]["model"] == digest(
        origin / "ridge-short/model.json"
    )
    m = market["universes"]["liquid"]
    c = "EVAAUSDT"
    j = m["symbols"].index(c)
    context = dict(
        relative=m["relative"][j],
        imbalance=m["imbalance"][j],
        activity=math.exp(m["activity"][j]),
        interest=m["metrics"][j][1],
        funding=m["funding_by_symbol"][j],
        asof=m["asof"],
    )
    folder = origin / "ridge-short"
    state = read(folder / "paper.json")
    history = read(L / "diagnosis" / (uid + ".json"))["rows"]
    rows = [r for r in history if t <= r["start"] < through]
    payment = read(R / f"case-inputs/paid-{through}.json")["paid"]
    packet["scene"]["vulnerable"] = [c]
    holds, _ = known_positions(state["trades"], state["positions"], t)
    assert holds[c] < 0 and context["asof"] == t - 3600
    proposed = outcomes(folder, aligned, L / "post-depth", state, rows, packet, through, payment)
    orders = prices_at(aligned, L / "post-depth", "liquid", t)
    signal = next(x for x in state["forecasts"] if x["boundary"] == t)
    params = signal["allocation"]
    changed, cash, fees, count, offset = adjust(
        holds,
        "focus",
        [c],
        orders,
        state["scenario"]["costs"],
        params.get("volume") if params.get("rate") else None,
        t,
    )
    assert count == 1 and 0 < abs(changed[c]) < abs(holds[c])
    assert abs(proposed["focus"]["fees"] - fees) < 1.0e-7
    record = dict(
        uid=uid,
        plan=q["snapshot"],
        symbol=c,
        signal=t,
        through=through,
        context=context,
        previous=holds[c],
        reduced=changed[c],
        quantity=changed[c] - holds[c],
        price=(cash - fees) / (changed[c] - holds[c]),
        fees=fees,
        lag=offset,
        choices=proposed,
        net=math.fsum(r["net"] for r in rows),
    )
    filename = F / f"counterfactual-{through}.json"
    frozen(filename, record)
    print(through, digest(filename), record["previous"], record["reduced"], record["lag"])
    for k, v in proposed.items():
        print(k, v["net"], v.get("delta"))


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
