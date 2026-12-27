from __future__ import annotations
from pathlib import Path
import csv, time, json, math, sys
from datetime import datetime, timezone
from statistics import mean
from sim.regime_observation import digest
from sim.group_ledger import read, frozen, verify
from sim.book_receipt import validate
from sim.basket import utc
from sim.rate_audit import write_csv
from sim.attribution import midpoint
from itertools import combinations

ROOT = Path("evaluations/live/forward")
RESEARCH = Path("evaluations/settled/factor-study")
KEY = "b8d95f5b04a9f71c2650347c4c0581b2a64654a15aba7e7a069280d0cf60a026"


def identity(root):
    manifest = root / "trial.json"
    assert digest(manifest) == KEY
    trial = read(manifest)
    assert digest(RESEARCH / "iteration/minute-fills/fresh-comparison.json") == trial["method"]
    assert all(digest(RESEARCH / f) == s for f, s in trial["sources"].items())
    assert all(digest(root / k / "model.json") == s for k, s in trial["versions"].items())
    assert len(trial["versions"]) == 18 and len(trial["symbols"]) == 20
    return trial


def receipt(root, trial, t):
    meta = root / "witness" / f"{t}.json"
    group = root / "events" / str(t)
    saved = root / "locks" / f"{t}.json"
    publication = read(saved)
    stamp = publication["stamp"]
    original = read(group / "decision.json")
    inputs = read(group / "inputs.json")
    assert publication["trial"] == KEY == original["trial"]
    assert publication["decision"] == digest(group / "decision.json")
    assert publication["inputs"] == original["inputs"] == digest(group / "inputs.json")
    assert (t - 480) * 1000 <= original["issued_ms"] <= stamp < t * 1000
    assert original["boundary"] == t and original["input_end"] == inputs["market_cutoff"] == t - 3600
    assert set(original["targets"]) == set(trial["versions"])
    assert len(inputs["verified_klines"]) == 20 and set(inputs["verified_klines"]) == set(trial["symbols"])
    assert inputs["hours"] * 16 <= inputs["coverage"] <= inputs["possible"]
    assert set(inputs["inputs"]) == {str(v) for v in range(trial["start"], t + 1, 3600)}
    folder = RESEARCH / "observations" / str(t)
    assert digest(folder / "issued.json") == inputs["inputs"][str(t)]
    a = read(folder / "receipt.json")
    p = read(folder / "issued.json")
    assert a["sha256"] == inputs["inputs"][str(t)] and p["issued_ms"] <= a["received"] < original["issued_ms"]
    assert all(digest(folder / f) == s for f, s in p["sha256"].items())
    for label, item in original["targets"].items():
        w = list(item["weights"].values())
        assert (
            set(item["weights"]) == set(trial["symbols"])
            and all(math.isfinite(v) for v in w)
            and sum(map(abs, w)) <= 1.000001
            and max(map(abs, w)) <= 0.250001
        )
        assert item["due"] == ((t - trial["start"]) % (3600 * item["stride"]) == 0)
    base = original["targets"]["base-relative"]["weights"]
    for label, item in inputs["factors"].items():
        weight = original["targets"][label]["weights"]
        assert math.isclose(
            math.fsum(abs(weight[s] - base[s]) for s in base), item["turnover"], abs_tol=1.0e-9
        )
    if not meta.exists():
        received = time.time_ns() // 1000000
        assert stamp <= received < t * 1000
        frozen(
            meta,
            dict(
                boundary=t,
                received=received,
                lock=digest(saved),
                decision=publication["decision"],
                market=a["sha256"],
            ),
        )
    attested = read(meta)
    assert stamp <= attested["received"] < t * 1000 and attested["lock"] == digest(saved)
    assert attested["decision"] == publication["decision"] and attested["market"] == a["sha256"]
    return attested, inputs, original


def before(t):
    trial = identity(ROOT)
    proof, context, order = receipt(ROOT, trial, t)
    print(
        "已核对",
        utc(t),
        len(order["targets"]),
        sum(v["due"] for v in order["targets"].values()),
        round(t - proof["received"] / 1000, 3),
        digest(ROOT / "witness" / f"{t}.json"),
    )
    print(
        "行情",
        len(context["verified_klines"]) * 25,
        max(context["verified_klines"].values()),
        context["breadth"],
        context["trigger"],
        len(context["prior_readings_retained"]),
    )
    print({k: round(v["turnover"], 5) for k, v in context["factors"].items()})


def after(t):
    spec = identity(ROOT)
    status = verify(ROOT)
    assert status["through"] == t and status["hours"] == (t - spec["start"]) // 3600
    checks = []
    for now in range(spec["start"], t + 1, 3600):
        folder = ROOT / "events" / str(now)
        market = read(folder / "market.json")
        for s, book in market["before"].items():
            validate(dict(boundary=now, symbol=s, time=book["received"], book=book), now, s, book["received"])
        if now == spec["end"]:
            continue
        proof, context, order = receipt(ROOT, spec, now)
        assert set(market["entries"]) == set(spec["symbols"])
        checks.append(
            [
                now,
                proof["received"],
                order["issued_ms"],
                digest(folder / "market.json"),
                digest(folder / "funding.json"),
                sum(v["due"] for v in order["targets"].values()),
            ]
        )
    rows = status["rows"]
    anchor = next(x for x in rows if x["group"] == "base-relative")
    portfolio = next(x for x in rows if x["group"] == "regime-half")
    detail = ROOT / "audits" / f"{t}.json"
    frozen(
        detail,
        dict(
            boundary=t,
            status=digest(ROOT / "status.json"),
            period=status["hours"],
            planned=checks,
            rollout=KEY,
        ),
    )
    print(
        "核对完成",
        utc(t),
        status["hours"],
        len(rows),
        len(checks),
        round(portfolio["net"] - anchor["net"], 5),
        digest(detail),
    )
    print([(x["group"], round(x["net"], 5), x["fills"]) for x in rows[:6]])


if __name__ == "__main__":
    step = sys.argv[1]
    assert step in ("before", "after")
    (before if step == "before" else after)(int(sys.argv[2]))
