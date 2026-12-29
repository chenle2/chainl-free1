from __future__ import annotations

import argparse
from pathlib import Path

import httpx
from forward_public_evaluate import material
from forward_public_inputs import ROOT as ORIGINAL
from forward_public_inputs import SPEC as TERMS
from forward_public_inputs import now
from pressure_audit import HOME

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.observed_top import first_snapshot
from sim.public_marks import settle
from sim.quote_recheck import book_window
from sim.regime_observation import digest

ROOT = HOME / "holding-path-162"
PLAN = ROOT.with_suffix(".json")
KEY = "7645043803cb13fc317e4f702e4da673a504575368700d092aa1046cc1c2f71b"
SPEC = read(PLAN)["design"]
PREVIOUS = HOME / "book-fallback-159"


def source(state, t, names, start, minutes, client):
    folder = ROOT / str(t) / str(minutes)
    due = start + 60 * minutes
    if minutes <= 60:
        home = PREVIOUS / str(t)
        earlier = read(home / f"diagnostic-{minutes}.json")
        require(earlier["start"] == start and earlier["due"] == due and earlier["diagnostic"], "上次时钟异常")
        if not earlier["first"]:
            return None
        stamp = earlier["first"]["time"]
        rows = read(home / "series.json")["rows"]
        raw = [v for v in rows if v[1] == stamp]
        observed, books = first_snapshot(raw, names, due * 1000, SPEC["时效毫秒"], SPEC["采集秒"] * 1000)
        require(observed == stamp, "既有观测无法复算")
        series = {}
        for name in names:
            item = read(home / "receipts" / (name + ".json"))
            series[name] = item["trade"], item["mark"], item["rates"]
        return observed, books, series
    home = folder / "quotes.json"
    if not home.exists():
        require(state is not None and due * 1000 <= now(), "评价时点未到")
        rows = book_window(state / "quotes.sqlite3", names, due * 1000, (due + SPEC["采集秒"]) * 1000)
        stamp, books = first_snapshot(rows, names, due * 1000, SPEC["时效毫秒"], SPEC["采集秒"] * 1000)
        require(stamp is not None, "缺少合格最优买卖价")
        frozen(home, {"time": stamp, "captured": now(), "raw": [r for r in rows if r[1] <= stamp]})
    snapshot = read(home)
    stamp, books = first_snapshot(snapshot["raw"], names, due * 1000, SPEC["时效毫秒"], SPEC["采集秒"] * 1000)
    require(stamp == snapshot["time"] and stamp <= snapshot["captured"], "报价时间错误")
    series = {}
    for name in names:
        current, _ = material(folder, name, start, stamp, client)
        source = read(PREVIOUS / str(t) / "receipts" / (name + ".json"))
        for i, column in enumerate(("trade", "mark", "rates")):
            require(
                (
                    current[i].tolist()
                    if i < 2 and hasattr(current[i], "tolist")
                    else [list(row) for row in current[i]]
                )[: len(source[column])]
                == source[column],
                "历史分钟或资金费发生变动",
            )
        series[name] = current
    return stamp, books, series


def calculate(t, minutes, state, client):
    first = read(ORIGINAL / str(t) / "books-0.json")
    wallet = first["accounts"]["原版"]
    names = sorted(v["symbol"] for v in wallet["trades"])
    start = first["start"]
    require(first["paper"] and len(names) == 2 and start == t + 900, "入场记录异常")
    captured = source(state, t, names, start, minutes, client)
    require(captured is not None, "估值时点缺失")
    stamp, books, series = captured
    account = settle(wallet, start, series, books, TERMS)
    require(account["valid"], "首次保护时点无法确定")
    if minutes <= 60:
        value = read(PREVIOUS / str(t) / f"diagnostic-{minutes}.json")["first"]["accounts"]["原版"]
        require(abs(account["net"] - value["net"]) < 1e-7, "历史报价结果不一致")
    summary = []
    for name, v in account["legs"].items():
        trade = v["entries"]
        direction = trade["side"]
        closing = books[name]["book"]["bids" if direction > 0 else "asks"][0][0]
        movement = direction * float(trade["qty"]) * (float(closing) - float(trade["entry"]))
        stopped = any(part["reason"] != "到期" for part in v["exits"])
        summary.append(
            {
                "symbol": name,
                "protected": stopped,
                "closed": v["exits"][-1]["time"],
                "reason": v["exits"][-1]["reason"],
                "gross": v["gross"],
                "net": v["net"],
                "fees": v["fee"],
                "funding": v["funding"],
                "best": v["maximum"],
                "worst": v["minimum"],
                "terminalPriceMove": movement,
                "ageMs": stamp - books[name]["event"],
            }
        )
    return {
        "start": start,
        "minutes": minutes,
        "end": stamp,
        "net": account["net"],
        "rate": account["net"] / ((stamp - start * 1000) / 3600000),
        "legs": summary,
        "plannedBeforeEnd": read(PLAN)["issued_ms"] < (start + minutes * 60) * 1000,
        "diagnostic": True,
        "real": False,
    }


def run(state, proxy):
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()),
        "历史依据变化",
    )
    baseline = read(PREVIOUS / "proof.json")
    require(all(digest(PREVIOUS / k) == v for k, v in baseline["files"].items()), "独立报价文件变化")
    reports = []
    with httpx.Client(proxy=proxy, timeout=10, trust_env=False) as client:
        for t in SPEC["时点"]:
            original = None
            for minutes in SPEC["检查"]:
                if (t + 900 + minutes * 60) * 1000 > now():
                    continue
                outcome = calculate(t, minutes, state, client)
                if minutes == 60:
                    original = outcome["net"]
                outcome["extraVsHour"] = outcome["net"] - original if minutes > 60 else None
                frozen(ROOT / str(t) / str(minutes) / "result.json", outcome)
                reports.append(outcome)
    files = {str(p.relative_to(ROOT)): digest(p) for p in sorted(ROOT.glob("*/*/**/*.json")) if p.is_file()}
    proof = {"plan": KEY, "script": digest(Path(__file__)), "files": files, "count": len(reports)}
    complete = len(reports) == len(SPEC["时点"]) * len(SPEC["检查"])
    frozen(ROOT / ("proof.json" if complete else "interim.json"), proof)
    print([(e["start"], e["minutes"], round(e["net"], 6), [v["reason"] for v in e["legs"]]) for e in reports])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path)
    cli.add_argument("--proxy")
    a = cli.parse_args()
    run(a.state, a.proxy)
