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
START = 1798329600


def replay(root, h):
    prepared = D / f"interest-flow-{START}.json"
    assert digest(prepared) == "4cc0d8990bee85b1f638611932cf97752dfb61eedc643a15e1b5a298bbb859e3"
    params = read(prepared)
    meta = read(root / "trial.json")
    assert params["issued"] < START * 1000 and params["market"] == digest(P / f"regimes/{START}.json")
    assert h in params["horizons"] and set(meta["symbols"]) == set(params["symbols"])
    finish = START + 3600 * h
    assert finish <= meta["end"]
    directory = Path("evaluations/settled/factor-study/observations") / str(START)
    assert (
        digest(directory / "factors.csv") == params["source"]
        and digest(directory / "issued.json") == params["packet"]
    )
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
    returns = {s: midpoint(b[s]) / midpoint(a[s]) - 1.0 for s in params["symbols"]}
    benchmark = mean(returns.values())
    result = {}
    ref = "equal-short"
    model = read(root / ref / "model.json")
    assert digest(root / ref / "model.json") == meta["versions"][ref]
    for label, weights in params["cases"].items():
        state = new_account(model, meta["versions"][ref], START)
        assert state["capital"] == params["capital"]
        assert set(weights) <= set(meta["symbols"]) and sum(abs(v) for v in weights.values()) <= 0.2000001
        with TemporaryDirectory() as tmp:
            for i, (market, signal, payment) in enumerate(history):
                replacement = None
                if signal:
                    plan = deepcopy(signal["targets"][ref])
                    plan["due"] = i == 0
                    plan["weights"] = {s: weights.get(s, 0.0) for s in meta["symbols"]}
                    replacement = dict(signal, targets={ref: plan})
                advance(state, Path(tmp), ref, replacement, market, payment, i == h)
        assert not state["invalid"] and len(state["hours"]) == h
        contributions = {s: math.fsum(x["pnl"][s] for x in state["hours"]) for s in weights}
        fees = math.fsum(x["fee"] for x in state["trades"])
        paid = math.fsum(math.fsum(v["amounts"].values()) for v in state["charges"])
        result[label] = dict(
            orders=len(state["trades"]),
            pnl=math.fsum(contributions.values()),
            fees=fees,
            paid=paid,
            contracts=contributions,
        )
        assert len(state["trades"]) == len(weights)
        print(label, h, result[label]["pnl"], fees, paid)
    benchmark = mean(returns[s] for s in params["controls"])
    delta = returns[params["watch"]] - benchmark
    destination = D / f"interest-review-{START}-{h}.json"
    frozen(
        destination,
        dict(
            prior=digest(prepared),
            start=START,
            end=finish,
            returns=returns,
            control=benchmark,
            relative=delta,
            views=result,
            direction=delta < 0,
            action=result[params["priority"]]["pnl"] > 0,
        ),
    )
    print(returns[params["watch"]], benchmark, delta, digest(destination))


if __name__ == "__main__":
    replay(Path(sys.argv[1]), int(sys.argv[2]))
