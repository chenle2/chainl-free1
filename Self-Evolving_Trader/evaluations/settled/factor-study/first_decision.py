import time
from pathlib import Path
from sim.trader_plans import read, ledger, relevant, plan_for, checksum, frozen
from sim.regime_observation import digest

t = 1798304400
p = Path("evaluations/live")
r = Path("/home/cl/chainl-free/state/perp")
m = read(p / "regimes" / f"{t}.json")
now = time.time_ns() // 1000000
a = ledger(Path("knowledge/cards/portfolio"))
s = read(r / "share-forecasts" / f"{t}.json")
out = {}
for uid, (folder, state, model) in relevant(p, r, r / "synchronized").items():
    if uid.startswith("adaptive."):
        assert s["model"][folder.name] == state["model"]
        raw = s["signal"]
        state = dict(
            state,
            pending=dict(
                boundary=raw["boundary"],
                input_end=raw["input_end"],
                issued=raw["issued_ms"] // 1000,
                allocation=raw["targets"][folder.name],
            ),
        )
    out[uid] = plan_for(uid, folder, state, model, m, a, now, True, 6)
end = time.time_ns() // 1000000
assert len(out) == 82 and end < t * 1000 and all(it["scene"]["issued"] * 1000 <= now for it in out.values())
f = p / "proposals" / f"{t}.json"
frozen(f, dict(boundary=t, issued_ms=end, started_ms=now, source=checksum(m), mode="事前记录", plans=out))
print(t - end / 1000, digest(f))
