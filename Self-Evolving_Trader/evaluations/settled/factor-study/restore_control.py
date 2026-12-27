from copy import deepcopy
from pathlib import Path
import sys, math, statistics
from sim.retained_positions import path_for, verify_period
from sim.trader_plans import relevant
from sim.group_ledger import read, frozen
from sim.regime_observation import digest


def report(original, aligned):
    live = Path("evaluations/live")
    terms = live / "studies-next/restore-1798318800.json"
    assert digest(terms) == "dd1e49e2c42f859eee90ee70b5d0b64381b969382dc1f82f99f66a688f454a91"
    spec = read(terms)
    t = spec["at"]
    stop = spec["end"]
    assert (
        spec["issued_ms"] < t * 1000
        and t + 3600 == stop
        and digest(live / f"proposals/{t}.json") == spec["plans"]
        and digest(live / f"proposals/{t - 3600}.json") == spec["previous"]
    )
    setup = read(live / "case-audits/hold-1798311600.json")
    sent = {i: verify_period(live, i) for i in range(setup["start"], stop + 1, 3600)}
    paid = read(Path(f"evaluations/settled/factor-study/case-inputs/paid-{stop}.json"))["paid"]
    profiles = relevant(live, original, aligned)
    latest = read(live / "retention/index.json")
    assert latest["through"] >= stop
    original_run = {r["uid"]: r for r in latest["results"]}
    details = []
    for key in spec["ids"]:
        folder, account, _ = profiles[key]
        series = read(live / "diagnosis" / (key + ".json"))["rows"]
        actual = path_for(key, folder, account, live, aligned, setup, series, sent, paid, stop)
        alternative = deepcopy(sent)
        item = alternative[t][key]
        assert item["choice"] == "scheduled"
        item["choice"] = "focus"
        item["scene"]["vulnerable"] = [spec["asset"]]
        half = path_for(key, folder, account, live, aligned, setup, series, alternative, paid, stop)
        values = []
        for use in (actual, half):
            (entry,) = [v for v in use["trace"] if v["start"] == t and v["end"] == stop]
            fills = [v for v in use["fills"] if v["time"] == t]
            values.append(
                dict(
                    net=entry["new"],
                    delta=entry["change"],
                    qty=sum(v["quantity"] for v in fills),
                    fees=sum(v["fee"] for v in fills),
                    trades=fills,
                )
            )
        (enrolled,) = [r for r in actual["fills"] if r["time"] == setup["start"]]
        assert enrolled["name"] == spec["asset"]
        (true,) = [r for r in original_run[key]["trace"] if r["start"] == t]
        assert math.isclose(true["new"], values[0]["net"], abs_tol=1.0e-6)
        diff = values[0]["net"] - values[1]["net"]
        details.append(
            dict(
                account=key,
                restore=values[0],
                hold=values[1],
                advantage=diff,
                base=abs(enrolled["actual"] * enrolled["price"]),
                bps=1.0e4 * diff / abs(enrolled["actual"] * enrolled["price"]),
            )
        )
    score = statistics.mean(row["bps"] for row in details)
    supported = score > 0 if any(v["restore"]["qty"] > 0 for v in details) else None
    path = live / f"studies-next/restore-result-{t}.json"
    frozen(
        path,
        dict(at=t, end=stop, prior=digest(terms), details=details, average_bps=score, supported=supported),
    )
    print(score, supported, digest(path))
    for v in details:
        print(v["account"], v["restore"]["qty"], v["restore"]["fees"], v["advantage"], v["bps"])


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
