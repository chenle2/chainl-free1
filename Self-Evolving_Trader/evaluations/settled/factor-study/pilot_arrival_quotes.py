from __future__ import annotations
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
import time
import json
import hashlib
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.synchronized import wait_for
from sim import book_receipt
from pressure_audit import HOME
from pilot_public_book import stamp, client, depth
from pilot_prompt_quotes import PUBLIC, DEST as QUICK
from pilot_signal_freeze import sealed
from pilot_prompt_policy import screen

PLAN = HOME / "quote-arrival-126.json"
KEY = "f129dad67166d872898a40d7e8e140e589a982c8d258cc4480eb44401a599260"
SPEC = read(PLAN)["design"]
ROOT = Path("evaluations/live/pilot-arrival")


def validate_inputs(t):
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    plan = read(sealed(t))
    at = plan["action"]
    assert at in SPEC["时刻"] and at == t + 900 and plan["paper"]
    names = screen(plan, dict(positions={}))[0]
    ident = sealed(t).with_name("receipt.json")
    assert read(ident)["input"] == digest(sealed(t)) and read(ident)["received"] < at * 1000
    if at != SPEC["时刻"][0]:
        previous = read(ROOT / "ledger" / f"{t}.json")
        assert previous["time"] == t and previous["paper"]
        names = sorted(set(names) | {k for a in previous["accounts"] for k in a["positions"]})
    return at, names, digest(ident)


def data(at):
    file = PUBLIC / f"{at}.json"
    proof = read(QUICK / str(at) / "receipt.json")
    assert digest(file) == proof["file"]
    record = read(file)
    assert record["checksum"] == hashlib.sha256(record["data"].encode()).hexdigest()
    current = json.loads(record["data"])
    assert current["action"] == at and current["paper"] and current["created"] <= proof["published"]
    assert proof["published"] < (at + 60) * 1000
    return current, proof


def capture(t):
    at, names, decision = validate_inputs(t)
    folder = ROOT / str(at)
    frozen(
        folder / "pre.json",
        dict(start=stamp(), plan=KEY, decision=decision, at=at, names=names, program=digest(Path(__file__))),
    )
    assert stamp() < at * 1000
    print("后续报价时点", at, names, flush=True)
    wait_for(at)
    with client() as io, ThreadPoolExecutor(max_workers=4) as pool:
        while not (QUICK / str(at) / "receipt.json").exists():
            if stamp() >= (at + 60) * 1000:
                raise ValueError("规定时点前未收到正式意向")
            time.sleep(0.03)
        current, proof = data(at)
        assert current["previous"]
        for lag in SPEC["延迟毫秒"]:
            target = proof["published"] + lag
            wait_for(target / 1000.0)
            first = stamp()
            items = list(pool.map(lambda s: depth(io, ("perp", s, at)), names))
            last = stamp()
            record = dict(
                delay=lag, target=target, opened=first, received=last, rows=items, reference=proof["file"]
            )
            frozen(folder / f"{lag}.json", record)
            print(lag, first - proof["published"], last - target, len(items), flush=True)


def check(t):
    at, names, decision = validate_inputs(t)
    folder = ROOT / str(at)
    start = read(folder / "pre.json")
    assert start["plan"] == KEY and start["decision"] == decision and start["at"] == at
    assert (
        start["names"] == names and start["program"] == digest(Path(__file__)) and start["start"] < at * 1000
    )
    current, proof = data(at)
    output = {}
    for lag in SPEC["延迟毫秒"]:
        record = read(folder / f"{lag}.json")
        assert record["target"] == proof["published"] + lag and record["delay"] == lag
        assert (
            record["reference"] == proof["file"]
            and record["target"] <= record["opened"] <= record["received"]
        )
        rows = record["rows"]
        assert [r["symbol"] for r in rows] == names
        usable = {}
        for r in rows:
            assert record["opened"] <= r["opened"] <= r["received"] <= record["received"]
            if not r["timely"] or r["received"] >= (at + 60) * 1000:
                continue
            if r["event"] < proof["published"] or r["received"] - r["opened"] > 2500:
                continue
            if not -250 <= r["received"] - int(r["event"]) <= 2500:
                continue
            book_receipt.validate(
                dict(time=r["received"], symbol=r["symbol"], book=r["book"], boundary=at),
                at,
                r["symbol"],
                r["received"],
            )
            usable[r["symbol"]] = r
        output[lag] = (record, usable)
    return current, proof, output


if __name__ == "__main__":
    act = sys.argv[1]
    t = int(sys.argv[2])
    if act == "sample":
        capture(t)
    elif act != "verify":
        raise ValueError("未知命令")
    _, proof, frames = check(t)
    print(
        "生成后接收毫秒",
        [(lag, r["received"] - proof["published"], len(b)) for lag, (r, b) in frames.items()],
    )
