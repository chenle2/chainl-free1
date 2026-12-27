from pathlib import Path
import csv
import time
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.basket import utc

SOURCE = Path("evaluations/settled/factor-study")
PLAN = SOURCE / "iteration/minute-fills/ake-substitute.json"
SIGNATURE = "90b74191c6c6af5328726c07a212e2db09238351b1c9c87e68ba21a6b6de2274"
LIVE = Path("evaluations/live")
TIME = 1798347600
FILE = LIVE / "forward-desk/theses" / f"replacement-{TIME}.json"


def record():
    raw = read(PLAN)
    assert (
        digest(PLAN) == SIGNATURE and raw["time"] == TIME and raw["observed"] < raw["issued_ms"] < TIME * 1000
    )
    origin = SOURCE / "observations" / str(TIME)
    observed = LIVE / "indicative" / str(raw["observed"])
    proof = read(origin / "issued.json")
    assert proof["issued_ms"] < raw["issued_ms"] and all(
        digest(origin / k) == s for k, s in proof["sha256"].items()
    )
    with (origin / "factors.csv").open(encoding="utf-8-sig") as fd:
        table = list(csv.reader(fd))[1:]
    order = sorted(table, key=lambda v: float(v[8]))
    coin, alt = raw["source"], raw["other"]
    assert coin in [r[2] for r in order[:4]]
    signals = {i[2]: i for i in table if i[2] in (coin, alt)}
    for row in signals.values():
        assert row[1] == utc(TIME - 3600)
    assert all(float(signals[coin][k]) > 0 and float(signals[alt][k]) < 0 for k in (6, 7, 11))
    with (observed / "by-symbol.csv").open(encoding="utf-8-sig") as fd:
        sample = [r for r in list(csv.reader(fd))[1:] if r[0] == "同一起点"]
    rows = [r for r in sample if r[1] == raw["uid"]]
    actual = {r[2]: float(r[7]) for r in rows}
    opposite = {r[2]: float(r[7]) for r in sample if r[1] == "global-accounts"}
    assert (
        abs(actual[coin] + 16.008) < 0.01
        and abs(sum(opposite.values()) - sum(actual.values()) - 14.63) < 0.01
    )
    held = read(LIVE / "forward" / raw["uid"] / "paper.json")
    assert held["next"] == TIME and held["positions"][coin]["qty"] < 0 and held["positions"][alt]["qty"] == 0
    events = [
        PLAN,
        observed / "by-symbol.csv",
        observed / "market.json",
        origin / "issued.json",
        LIVE / "forward/audits" / f"{TIME - 3600}.json",
    ]
    obj = dict(
        plan=SIGNATURE,
        cutoff=raw["observed"],
        cases=[coin, alt],
        observed=signals,
        issued=raw["issued_ms"],
        units=held["positions"][coin]["qty"],
        evidence={str(p): digest(p) for p in events},
    )
    now = time.time_ns() // 1000000
    if not FILE.exists():
        assert now < TIME * 1000
        frozen(FILE, dict(**obj, registered=now, code=digest(Path(__file__))))
    lock = read(FILE)
    assert lock["issued"] < lock["registered"] < TIME * 1000 and all(obj[k] == lock[k] for k in obj)
    print(lock["registered"], lock["units"], digest(FILE))


if __name__ == "__main__":
    record()
