from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from sim.basket import utc
from sim.group_ledger import frozen, read
from sim.live_table import write
from sim.valuation_intervals import marked_cash

DEST = Path("evaluations/live/clock-audits")


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def positions(data, stop):
    return dict(
        identity=data["model"],
        since=data["first"],
        trades=[r for r in data["trades"] if r["ts"] < stop * 1000],
        charges=[r for r in data["charges"] if r["time"] < stop],
        decisions=[r for r in data["forecasts"] if r["boundary"] < stop],
    )


def observe(folder, stop):
    if stop % 3600 or time.time() < stop:
        raise ValueError("仅核对已收盘整点")
    image = folder / "depth" / f"{stop}.json"
    complete = read(image)
    names = sorted(x.parent.name for x in folder.glob("*/paper.json"))
    report = {}
    inputs = {}
    assert len(names) == 24 and all(0 < stop * 1000 - v["received"] <= 30000 for v in complete.values())
    for name in names:
        state = read(folder / name / "paper.json")
        assert state["next"] >= stop and state["mark"]["time"] >= stop - 3600
        assert not state["deferred"] or state["deferred"]["start"] >= stop
        ledger = positions(state, stop)
        assert ledger["decisions"][-1]["boundary"] == stop - 3600
        assert ledger["charges"][-1]["time"] == stop - 3600
        assert max(d["issued"] - d["boundary"] for d in ledger["decisions"]) < 0
        inputs[name] = fingerprint(ledger)
        started = state["first"]
        last, units = marked_cash(folder, state, stop)
        opening, _ = marked_cash(folder, state, stop - 3600)
        measures = {}
        for anchor in sorted(
            set(
                [
                    stop - 3600,
                    stop - 24 * 3600,
                    started,
                    1798236000,
                    1798254000,
                    1798261200,
                    1798282800,
                    1798290000,
                    1798297200,
                ]
            )
        ):
            if not started <= anchor < stop:
                continue
            if anchor == 1798286400:
                continue
            base, _ = marked_cash(folder, state, anchor)
            moves = math.fsum(last.values()) - math.fsum(base.values())
            measures[str(anchor)] = [round(moves, 8), round(moves * 3600 / (stop - anchor), 8)]
        report[name] = dict(
            equity_change=math.fsum(last.values()),
            last_net=math.fsum(last.values()) - math.fsum(opening.values()),
            windows=measures,
            open_count=sum(abs(v) > 1.0e-10 for v in units.values()),
        )
    DEST.mkdir(parents=True, exist_ok=True)
    proof = DEST / f"close-{stop}.json"
    candidate = dict(
        stop=stop, depth=hashlib.sha256(image.read_bytes()).hexdigest(), input_hashes=inputs, reported=report
    )
    if not proof.exists():
        frozen(proof, dict(candidate, seen_ms=time.time_ns() // 1000000))
    current = read(proof)
    assert all(current[k] == v for k, v in candidate.items())
    print(
        "verified", utc(stop), len(report), len(complete), "seen", round(current["seen_ms"] / 1000 - stop, 2)
    )


def check(folder, stop):
    result = read(DEST / f"close-{stop}.json")
    assert result["depth"] == hashlib.sha256((folder / "depth" / f"{stop}.json").read_bytes()).hexdigest()
    rows = []
    for name, record in result["reported"].items():
        state = read(folder / name / "paper.json")
        assert fingerprint(positions(state, stop)) == result["input_hashes"][name]
        last, _ = marked_cash(folder, state, stop)
        assert math.isclose(math.fsum(last.values()), record["equity_change"], abs_tol=1.0e-7)
        if state["hours"][-1]["end"] == stop:
            h = state["hours"][-1]
            assert not h["invalid"]
            assert math.isclose(math.fsum(h["pnl"].values()), record["last_net"], abs_tol=1.0e-7)
        for start, values in record["windows"].items():
            a = int(start)
            quote, _ = marked_cash(folder, state, a)
            raw = math.fsum(last.values()) - math.fsum(quote.values())
            assert abs(raw - values[0]) < 1.0e-7 and abs(values[1] - raw * 3600 / (stop - a)) < 1.0e-7
            rows.append(
                [name, utc(a), utc(stop), (stop - a) // 3600, values[0], values[1], record["open_count"]]
            )
    write(
        DEST / f"valuation-{stop}.csv",
        ["账户", "开始 UTC", "截至 UTC", "小时", "净收益", "平均每小时", "期末持仓数"],
        rows,
    )
    print("verified", len(rows), len(result["reported"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("stop", type=int)
    args = cli.parse_args()
    observe(args.folder, args.stop)
