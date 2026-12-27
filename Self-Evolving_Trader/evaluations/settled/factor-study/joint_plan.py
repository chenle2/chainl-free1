from __future__ import annotations
import sys
import math
import time
from pathlib import Path
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sizing_forward import OPEN, END, verify, OUT, BOOK
from paired_live import verify_plan

CODE = "952086d91afdf72cc1be317d4866669f8815376663924b31a0d8d9e89d48dc0d"
RULE = OUT / "combined-orders.json"
FOLDER = BOOK.parent / "forward-desk/joint-orders"
FILE = FOLDER / "committed.json"


def build():
    assert digest(RULE) == CODE
    info = read(RULE)
    assert all(digest(Path(k)) == v for k, v in info["sources"].items())
    base = verify_plan(OPEN)
    other = verify()
    assert other["issued_ms"] < info["issued_ms"] < OPEN * 1000
    spec = info["design"]
    assert spec["start"] == OPEN and spec["end"] == END
    keys = spec["indices"]
    profiles = {}
    for index, (left, right) in enumerate(spec["amounts"]):
        assert left + right == 7500
        first, second = [base["pairs"][str(uid)]["allocation"] for uid in keys]
        assert set(first) == set(second)
        pairs = {s: (left * first[s] + right * second[s]) / spec["capital"] for s in first}
        assert (
            math.fsum(abs(x) for x in pairs.values()) <= 0.750001 and max(map(abs, pairs.values())) < 0.250001
        )
        profiles[str(index)] = dict(
            title=f"反弹减半 {left}，优先留仓 {right}", allocation=pairs, first=left, second=right
        )
    return dict(code=digest(Path(__file__)), policy=CODE, issue=info["issued_ms"], pairs=profiles)


def verify_composite():
    expected = build()
    plan = read(FILE)
    assert all(plan[k] == v for k, v in expected.items())
    assert expected["issue"] <= plan["stamp"] < OPEN * 1000
    print("合并比较", len(plan["pairs"]), round(OPEN - plan["stamp"] * 0.001, 3), digest(FILE))
    return plan


def seal():
    terms = build()
    FOLDER.mkdir(exist_ok=True, parents=True)
    if not FILE.exists():
        stamp = time.time_ns() // 1000000
        assert stamp < OPEN * 1000
        frozen(FILE, dict(**terms, stamp=stamp))
    verify_composite()


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal()
    else:
        verify_composite()
