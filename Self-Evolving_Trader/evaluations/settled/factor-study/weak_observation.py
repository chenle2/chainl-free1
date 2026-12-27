from pathlib import Path
import csv
import time
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc

STUDY = Path("evaluations/settled/factor-study")
PLAN = STUDY / "iteration/minute-fills/weak-long-review.json"
VERSION = "4cbfd07d89ff3df385ef99a1d5055451a5c1474effa7d5025b2bcd517fefbbe5"
BOOK = Path("evaluations/live/forward")
ADVICE = BOOK.parent / "forward-desk"
GESTURE = ADVICE / "theses/weak-1798344000.json"
TIME = 1798344000
SCHEMES = ("维持持仓", "1000PEPE减半", "WLD减半", "两个多头各减四分之一", "平掉1000PEPE")


def observe():
    original = read(PLAN)
    assert digest(PLAN) == VERSION and original["when"] == TIME
    symbols = original["assets"]
    account = original["cases"][0]
    info = read(BOOK / "trial.json")
    checks = []
    inputs = {}
    for t in range(TIME - 7200, TIME + 1, 3600):
        path = STUDY / "observations" / str(t)
        document = read(path / "issued.json")
        receipt = read(path / "receipt.json")
        assert (
            digest(path / "issued.json") == receipt["sha256"]
            and document["issued_ms"] <= receipt["received"] < t * 1000
        )
        assert all(digest(path / k) == v for k, v in document["sha256"].items())
        assert document["time"] == t
        if t == TIME:
            assert original["issued_ms"] < document["issued_ms"]
        with (path / "factors.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.reader(stream))[1:]
        assert [r[2] for r in rows] == info["symbols"] and all(r[1] == utc(t - 3600) for r in rows)
        ranked = sorted(rows, key=lambda r: float(r[8]))
        key = next(i for i, r in enumerate(ranked) if r[2] == symbols[0])
        target = ranked[key]
        flow, interest, gap = map(float, (target[5], target[6], target[8]))
        checks.append(
            dict(
                at=t,
                cutoff=t - 3600,
                low_rank=key + 1,
                flow=flow,
                interest=interest,
                gap=gap,
                hit=key < 4 and flow < 0 and interest > 0,
            )
        )
        inputs[str(t)] = receipt["sha256"]
    return original, account, symbols, checks, inputs


def seal():
    original, uid, names, checks, inputs = observe()
    evidence = BOOK / "audits" / f"{TIME - 3600}.json"
    source = digest(evidence)
    assert read(evidence)["status"] == digest(BOOK / "status.json")
    state = read(BOOK / uid / "paper.json")
    assert state["mark"]["time"] == TIME - 3600 and state["next"] == TIME
    quantities = {s: state["positions"][s]["qty"] for s in names}
    eligible = all(row["hit"] for row in checks) and min(quantities.values()) > 0.0
    raw = dict(
        plan=VERSION,
        account=uid,
        assets=names,
        units=quantities,
        asof=source,
        stamp=TIME,
        eligible=eligible,
        checks=checks,
        proof=inputs,
        actions=list(SCHEMES),
    )
    now = time.time_ns() // 1000000
    if not GESTURE.exists():
        assert now < TIME * 1000
        frozen(GESTURE, dict(**raw, issued_ms=now))
    ticket = read(GESTURE)
    assert (
        ticket["issued_ms"] < TIME * 1000
        and ticket["issued_ms"] > original["issued_ms"]
        and all(ticket[k] == v for k, v in raw.items())
    )
    print(ticket["eligible"], ticket["issued_ms"], digest(GESTURE))
    print([(v["low_rank"], round(v["flow"], 3), round(v["interest"], 3), round(v["gap"], 3)) for v in checks])


if __name__ == "__main__":
    seal()
