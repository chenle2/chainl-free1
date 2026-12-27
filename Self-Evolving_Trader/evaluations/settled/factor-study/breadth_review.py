from __future__ import annotations
import time
from pathlib import Path
import math
import sys
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.attribution import midpoint
from paired_live import verify_plan, ROOT
from sizing_forward import OPEN, DEST, verify, records, OUT, BOOK
from flow_reversal import data

KEY = "3e41c219662dc2cd0b5e35edb7272b2eedbc8fb07d716dad9f93dba34cb5ac11"
DESIGN = OUT / "rising-breadth.json"
TARGET = OPEN + 3600
DIR = BOOK.parent / "forward-desk/short-reaction"
FILE = DIR / "decision.json"


def decide(q, price, steps, signaled, cut):
    gross = math.fsum(abs(x) * price[s] for s, x in q.items())
    sales = math.fsum(-x * price[s] for s, x in q.items() if x < 0.0)
    net = math.fsum(x * price[s] for s, x in q.items())
    if not signaled or gross <= 0 or net >= -0.2 * gross:
        return dict(active=False, gross=gross, net=net, plans=[{} for _ in range(5)])
    target = -net * cut
    out = []
    for mode in range(5):
        relative = {}
        for s, qty in q.items():
            if not qty or not mode:
                continue
            ratio = 0.0
            if mode in (1, 2) and qty < 0:
                ratio = target / sales if mode == 1 else -net / sales
            if mode in (3, 4):
                ratio = target / gross if mode == 3 else 1.0
            if not ratio:
                continue
            rule = steps[s]
            delta = round(math.floor(abs(qty) * ratio / rule["step"] + 1.0e-8) * rule["step"], 12)
            if delta + 1e-9 < rule["minimum"]:
                continue
            keep = round(abs(qty) - delta, 12)
            assert keep >= -1e-8
            relative[s] = math.copysign(keep, qty) if keep >= rule["minimum"] else 0.0
        out.append(relative)
    return dict(active=True, gross=gross, net=net, plans=out)


def prepare():
    spec = read(DESIGN)
    assert digest(DESIGN) == KEY and all(digest(Path(k)) == v for k, v in spec["sources"].items())
    rule = spec["design"]
    assert rule["t"] == TARGET and rule["observed"] < spec["issued_ms"] < 1000 * TARGET
    estimates = []
    proof = {}
    for t in range(TARGET - 7200, TARGET + 3600, 3600):
        fields, source = data(t)
        proof[str(t)] = source
        estimates.append(
            dict(
                clock=t,
                up=sum(v["recent"] > 0 for v in fields.values()),
                buyers=sum(v["flow_slow"] > 0 for v in fields.values()),
            )
        )
    assert source["stamp"] <= spec["issued_ms"]
    signal = all(r["up"] >= rule["active"] for r in estimates) and estimates[-1]["buyers"] >= rule["buys"]
    formal = verify()
    sides = verify_plan(OPEN)
    orders = read(BOOK / f"events/{OPEN}/market.json")["entries"]
    levels = {s: midpoint(r["book"]) for s, r in orders.items()}
    sizes = {s: r["rules"] for s, r in orders.items()}
    proposals = {}
    for arm, accounts, folder, identity in (
        ("limits", formal, DEST / str(OPEN), "outcome.json"),
        ("sides", sides, ROOT / f"{OPEN}-{OPEN}", "evidence.json"),
    ):
        path = folder / "orders.csv"
        assert digest(path) == read(folder / identity)["files"]["orders.csv"]
        proof[arm] = digest(path)
        rows = records(path)
        for idx in accounts["pairs"]:
            holdings = {r[1]: float(r[3]) for r in rows if r[0] == idx}
            assert len(holdings) == sum(r[0] == idx for r in rows)
            proposals[arm + "-" + idx] = dict(
                group=arm,
                index=int(idx),
                initial=holdings,
                **decide(holdings, levels, sizes, signal, rule["share"]),
            )
    assert len(proposals) == 19 and proposals["limits-0"]["active"]
    return dict(
        source=KEY,
        code=digest(Path(__file__)),
        at=TARGET,
        decision=spec["issued_ms"],
        inputs=proof,
        indicators=estimates,
        books=proposals,
        hit=signal,
    )


def marked():
    proposal = prepare()
    record = read(FILE)
    assert all(record[k] == v for k, v in proposal.items())
    assert record["decision"] <= record["time"] < TARGET * 1000
    active = [k for k, z in record["books"].items() if z["active"]]
    print(record["indicators"], len(active), active)
    print(digest(FILE), round(TARGET - record["time"] * 0.001, 3))
    return record


def seal():
    DIR.mkdir(exist_ok=True)
    if not FILE.exists():
        plan = prepare()
        now = time.time_ns() // 1000000
        assert plan["decision"] <= now < TARGET * 1000
        frozen(FILE, dict(plan, time=now))
    marked()


if __name__ == "__main__":
    if sys.argv[1] == "write":
        seal()
    elif sys.argv[1] == "read":
        marked()
    else:
        raise ValueError("缺少操作")
