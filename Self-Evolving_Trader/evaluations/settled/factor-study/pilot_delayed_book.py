from __future__ import annotations

import sys
import time
from pathlib import Path

from forward_margin_history import KEY as MAIN
from forward_margin_history import ROOT as LIVE
from forward_margin_history import SPEC as RISK
from forward_margin_orders import STEPS, fees
from pressure_audit import HOME

from sim.delayed_book import evaluate_delay
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.regime_observation import digest

OUTPUT = HOME / "delayed-book-234"
ROOT = Path("evaluations/live/delayed-book-234")
PLAN = OUTPUT.with_suffix(".json")
KEY = "fc5635e4e50652fbf1d6eb705d369e0196dc4c0f77fe20b38c6a66439a1a1601"
SPEC = read(PLAN)["design"]


def evaluate(t, archive):
    folder = LIVE / str(t)
    historical = t == SPEC["回归"]
    require(historical or (t in SPEC["预设"] and read(PLAN)["issued_ms"] < t * 1000), "时点未事先登记")
    review = read(folder / "review.json")
    orders = read(folder / "orders.json")
    start = t + 60 * SPEC["入场分钟"]
    require(
        review["plan"] == orders["plan"] == MAIN
        and review["paper"]
        and orders["paper"]
        and orders["published"] < start * 1000
        and review["start"] == start,
        "原观察依据错误",
    )
    require(all(digest(folder / k) == v for k, v in review["files"].items()), "原始资料有变动")
    report = {
        "paper": True,
        "history": historical,
        "start": start,
        "order": digest(folder / "orders.json"),
        "reference": digest(folder / "review.json"),
        "meta": archive,
        "rows": [],
    }
    if not review["valid"]:
        report["reason"] = "原始盘口未结清"
        return report
    names = [v["symbol"] for v in orders["selected"]]
    first = read(folder / "books-0.json")
    close = read(folder / "books-60.json")
    activity = read(folder / "shadow-books.json")
    require(
        activity["source"] == digest(folder / "books-0.json") and close["received"] == review["end"],
        "行情证据时间不符",
    )
    data = {}
    for name in names:
        source = read(folder / "receipts" / (name + ".json"))
        require(
            source["symbol"] == name
            and source["start"] == start
            and source["finish"] == close["received"]
            and source["received"] <= review["known"],
            "行情范围有变化",
        )
        data[name] = (source["trade"], source["mark"], source["rates"])
    rows = evaluate_delay(start, first, close, activity["records"], orders, data, fees(), STEPS, RISK, SPEC)
    for r in rows:
        if r["delay"]:
            continue
        reference = [
            a
            for a in review["scaled"]
            if a["rule"] == "原版"
            and a["factor"] == r["factor"]
            and a["leverage"] == SPEC["杠杆"]
            and a["maintenance"] == SPEC["维护率"]
        ]
        require(
            len(reference) == 1
            and reference[0]["result"]["valid"] == r["valid"]
            and len(r["wallet"]["trades"]) == reference[0]["trades"],
            "按时账户数量变化",
        )
        if r["valid"]:
            require(abs(reference[0]["result"]["net"] - r["net"]) < 1e-8, "按时账户净额变化")
    report.update(rows=rows, end=close["received"])
    return report


def main(t):
    require(
        digest(PLAN) == KEY
        and not SPEC["交易"]
        and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "资料变动",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/delayed_book.py"))}
    historical = t == SPEC["回归"]
    proof = OUTPUT / "proof.json"
    if not historical:
        require(
            read(proof)["model"] == meta["model"]
            and digest(OUTPUT / "first.json") == read(proof)["files"]["first.json"],
            "独立数据前的复演尚未完成",
        )
    report = evaluate(t, meta)
    path = OUTPUT / "first.json" if historical else ROOT / str(t) / "review.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        frozen(path, {"result": report, "known": time.time_ns() // 1000000})
    require(read(path)["result"] == report, "报价重放差异")
    if historical:
        frozen(proof, {**meta, "files": {"first.json": digest(path)}})
    print("延后入场核对", t, [(r["factor"], r["delay"], r["net"], r["sameSize"]) for r in report["rows"]])


if __name__ == "__main__":
    main(int(sys.argv[1]))
