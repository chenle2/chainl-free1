from pathlib import Path
import sys
import hashlib
import time
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc
from fresh_trial import cohort, source_view, trades, START, DEST
from minute_table import OUT

TARGET = DEST.parent / "forward-desk" / "slow-clocks"
METHOD = "b69976b1876572d785739973faad89f1c4c2ff389fb05327dc30438d2e0c0187"
KEEP = ("base-relative", "regime-half")


def confirm(state, t):
    plan = OUT / "intraday-clocks.json"
    assert digest(plan) == METHOD and all(digest(OUT / f) == sha for f, sha in read(plan)["sources"].items())
    models, spec = cohort()
    assert t in (START, START + 21600)
    recorded = DEST / "events" / str(t)
    decision = read(recorded / "decision.json")
    proof = read(recorded / "inputs.json")
    assert decision["boundary"] == t and digest(recorded / "inputs.json") == decision["inputs"]
    assert decision["issued_ms"] < t * 1000 and all(decision["targets"][k]["due"] for k in KEEP)
    views, ref = source_view(state, spec, t)
    panel = views.panel
    official = hashlib.sha256(
        np.stack([panel.open, panel.high, panel.low, panel.close, panel.volume, panel.buy, panel.funding])
        .astype("<f8")
        .tobytes()
    ).hexdigest()
    assert (
        proof["panel"] == official
        and proof["btc_prior"] == hashlib.sha256(np.asarray(ref, dtype="<f8").tobytes()).hexdigest()
    )
    history = list(range(START, t + 1, 3600))
    first = spec["forecast_start"]
    assert first == 1796263200
    rows = {}
    for slot in range(12):
        anchor = first + slot * 21600
        modified = dict(spec, forecast_start=anchor)
        old, evidence = trades(modified, models, views, ref, t, history)
        assert evidence["inputs"] == proof["inputs"] and evidence["archives"] == proof["archives"]
        for k in KEEP:
            item = old[k]
            assert item["due"] and item["volume"] == decision["targets"][k]["volume"]
            assert item["reinvest"] and item["stride"] == 6
            if not slot:
                assert item == decision["targets"][k]
            weights = item["weights"]
            assert list(weights) == spec["symbols"]
            assert (
                max(abs(v) for v in weights.values()) <= 0.2500001
                and sum(abs(v) for v in weights.values()) <= 1.000001
            )
            rows.setdefault(k, []).append(
                dict(anchor=anchor, index=slot, net=sum(weights.values()), weights=weights)
            )
    TARGET.mkdir(parents=True, exist_ok=True)
    dest = TARGET / f"plans-{t}.json"
    creation = time.time_ns() // 1000000
    if not dest.exists():
        if t > START:
            assert creation < t * 1000
        frozen(
            dest,
            dict(
                rule=METHOD,
                at=t,
                issued=creation,
                order=digest(recorded / "decision.json"),
                features=official,
                code=digest(Path(__file__)),
                plans=rows,
            ),
        )
    log = read(dest)
    assert log["order"] == digest(recorded / "decision.json") and log["plans"] == rows
    print(utc(t), digest(dest), log["issued"], round(t - log["issued"] / 1000, 2))
    for k, v in rows.items():
        w = np.array([list(r["weights"].values()) for r in v])
        d = abs(w - w[0]).sum(1)
        print(
            k,
            len(np.unique(w.round(8), axis=0)),
            round(float(d.mean()), 5),
            round(float(d.max()), 5),
            round(float(abs(w.mean(0) - w[0]).sum()), 5),
        )


if __name__ == "__main__":
    confirm(Path(sys.argv[1]), int(sys.argv[2]))
