from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
import math, sys
from sim.group_ledger import read, frozen, advance, validate_events
from sim.paper import new_account
from sim.attribution import midpoint
from sim.regime_observation import digest
from statistics import mean

P = Path("evaluations/live")
D = P / "studies-next"
START = 1798326000


def replay(root, h):
    prepared = D / f"breadth-{START}.json"
    assert digest(prepared) == "9dad0d80fe3eb9ca0d80a9a6588a75b3b5aae894305f906d02de5abdd9b0b584"
    params = read(prepared)
    meta = read(root / "trial.json")
    assert params["issued"] < START * 1000 and params["market"] == digest(P / f"regimes/{START}.json")
    assert h in params["clock"] and set(meta["symbols"]) == set(params["population"])
    finish = START + 3600 * h
    assert finish <= meta["end"]
    history = []
    for t in range(START, finish + 1, 3600):
        d = root / "events" / str(t)
        market = read(d / "market.json")
        signal = funding = None
        if t < finish:
            signal = read(d / "decision.json")
            funding = read(d / "funding.json")
            validate_events(meta, signal, market, funding)
        history.append((market, signal, funding))
    a = history[0][0]["before"]
    b = history[-1][0]["before"]
    returns = {s: midpoint(b[s]) / midpoint(a[s]) - 1.0 for s in params["population"]}
    benchmark = mean(returns.values())
    result = {}
    for label in params["cases"]:
        folder = root / label
        model = read(folder / "model.json")
        assert digest(folder / "model.json") == meta["versions"][label]
        state = new_account(model, meta["versions"][label], START)
        assert state["capital"] == params["capital"]
        with TemporaryDirectory() as tmp:
            for i, (market, signal, funding) in enumerate(history):
                replacement = None
                if signal:
                    plan = deepcopy(signal["targets"][label])
                    sign = 1.0 if label == "equal-long" else -1.0
                    assert all(abs(q - 0.05 * sign) < 1e-8 for q in plan["weights"].values())
                    assert plan["stride"] == 6 and i < 6
                    plan["due"] = i == 0
                    replacement = dict(signal, targets={label: plan})
                advance(state, Path(tmp), label, replacement, market, funding, i == h)
        amounts = {s: math.fsum(x["pnl"][s] for x in state["hours"]) for s in meta["symbols"]}
        net = math.fsum(amounts.values())
        fees = math.fsum(v["fee"] for v in state["trades"])
        paid = math.fsum(math.fsum(v["amounts"].values()) for v in state["charges"])
        result[label] = dict(orders=len(state["trades"]), pnl=net, fees=fees, paid=paid, contracts=amounts)
        print(label, h, net, fees, paid)
    dest = D / f"breadth-review-{START}-{h}.json"
    frozen(
        dest,
        dict(
            prior=digest(prepared),
            start=START,
            end=finish,
            returns=returns,
            average=benchmark,
            views=result,
            direction=benchmark < 0,
            side=result["equal-short"]["pnl"] <= 0,
        ),
    )
    print(benchmark, digest(dest))


if __name__ == "__main__":
    replay(Path(sys.argv[1]), int(sys.argv[2]))
