from __future__ import annotations
import math
from pathlib import Path
import sys
import time
from family_report import ROOT
from sim.trader_view import known_positions
from sim.regime_observation import digest
from sim.attribution import midpoint
from sim.group_ledger import read, frozen
from decision_clock import SOURCE, DESK, HOUR

SPEC = ROOT / "recheck-before-entry.json"
KEY = "a4d3e6b4903bef38ae4a075a0409cceafb775cbc17cd23a1b50ea912931eb196"
DESIGN = read(SPEC)["design"]
TIMES = DESIGN["when"]
STOP = DESIGN["stop"]
BASE = DESK / "quote-confirmation"


def snapshot(t, latest, universe):
    folder = SOURCE.parent / "indicative"
    times = sorted(
        int(p.name)
        for p in folder.iterdir()
        if p.is_dir() and p.name.isdigit() and (t - 1020) * 1000 <= int(p.name) <= (t - 780) * 1000
    )
    for tick in reversed(times):
        file = folder / str(tick) / "market.json"
        if tick >= latest or not file.is_file():
            continue
        observed = read(file)
        if not set(universe) <= set(observed):
            continue
        age = [tick - observed[s]["received"] for s in universe]
        seen = [observed[s]["received"] - observed[s]["E"] for s in universe]
        if min(age) < 0 or max(age) > 30000 or min(seen) < -2000 or max(seen) > 30000:
            continue
        prices = {s: midpoint(observed[s]) for s in universe}
        return file, prices, tick, max(age), max(seen)
    return None, {}, None, None, None


def decide(t):
    assert (
        t in TIMES
        and digest(SPEC) == KEY
        and all(digest(Path(k)) == v for k, v in read(SPEC)["sources"].items())
    )
    issued = DESK / f"plans/{t}.json"
    dossier = DESK / f"received/{t}.json"
    packet = read(issued)
    ack = read(dossier)
    assert ack["sha256"] == digest(issued) and packet["issued_ms"] <= ack["stamp"] < 1000 * t
    opener = SOURCE / f"events/{t - HOUR}/before.json"
    previous = read(opener)
    symbols = read(SOURCE / "trial.json")["symbols"]
    base = {s: midpoint(previous[s]) for s in symbols}
    book, now, stamp, age, lag = snapshot(t, packet["started_ms"], symbols)
    refs = {str(p): digest(p) for p in (SPEC, issued, dossier, opener)}
    if book is not None:
        refs[str(book)] = digest(book)
    mode = "历史核对" if t == TIMES[0] else "事前复核"
    result = {}
    for uid, p in packet["plans"].items():
        name = uid.split(".", 1)[1]
        scene = p["scene"]
        state = read(SOURCE / name / "paper.json")
        held, n = known_positions(state["trades"], symbols, scene["issued"])
        assert n == scene["prior_orders"] and scene["cutoff"] == t - HOUR and scene["stamp"] == t
        direction = math.fsum(held[k] * base[k] for k in held)
        hit = p["choice"] == "half" and not scene["due"] and abs(direction) > 1.0e-7
        signed = None
        count = None
        if book is not None:
            changes = {s: now[s] - base[s] for s in symbols}
            signed = math.fsum(held[s] * changes[s] for s in symbols)
            count = sum(d * direction < 0 for d in changes.values())
        wide = bool(hit and count is not None and count >= 11)
        hurt = bool(hit and signed is not None and signed < -1.0e-7)
        result[name] = dict(
            signal=hit,
            units=held,
            net=round(direction, 8),
            against=count,
            mark=round(signed, 8) if signed is not None else None,
            actions=[False, hit, wide, hurt, wide and hurt],
            forecast=p["choice"],
        )
    assert len(result) == 18
    return dict(
        design=KEY,
        version=digest(Path(__file__)),
        source=refs,
        received=ack["stamp"],
        snapshot=stamp,
        history=mode,
        age=age,
        lag=lag,
        decision=t,
        entries=result,
    )


def verify(t):
    packet = read(BASE / f"plans/{t}.json")
    trial = decide(t)
    assert all(packet[k] == v for k, v in trial.items())
    if t == TIMES[0]:
        assert t * 1000 < packet["issued"] < (t + HOUR) * 1000
    else:
        assert packet["received"] <= packet["issued"] < t * 1000
    return packet


def freeze(t, mode):
    assert mode in ("write", "read")
    target = BASE / f"plans/{t}.json"
    if mode == "write" and not target.is_file():
        raw = decide(t)
        stamp = time.time_ns() // 1000000
        assert stamp < (t + HOUR * (t == TIMES[0])) * 1000
        frozen(target, dict(**raw, issued=stamp))
    saved = verify(t)
    active = [r for r in saved["entries"].values() if r["signal"]]
    print(
        t,
        saved["history"],
        saved["snapshot"],
        saved["age"],
        saved["lag"],
        [sum(v["actions"][i] for v in active) for i in range(5)],
        digest(target),
    )


if __name__ == "__main__":
    freeze(int(sys.argv[1]), sys.argv[2])
