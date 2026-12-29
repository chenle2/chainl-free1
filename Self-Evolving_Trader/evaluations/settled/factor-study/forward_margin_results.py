from __future__ import annotations

import sys
from pathlib import Path

import httpx
from forward_margin_history import KEY, SPEC, Window
from forward_margin_orders import fees, incoming, previous, receipt
from forward_public_evaluate import material
from forward_public_inputs import now
from forward_top_trial import STEPS, TERMS
from pilot_entry_memory import SPEC as PARAMETERS
from pilot_entry_memory import later, threshold

from sim.entry_memory import identifier, learn
from sim.entry_shadow import assess
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.margin_quote import settle_exposure
from sim.public_marks import settle
from sim.quote_recheck import book_window
from sim.regime_observation import digest


def cases(window, entry, plans, markets, exit_record, state):
    prior, refs = previous(window, read(window.path / "intent.json")["issued"])
    require(refs == plans["historyRefs"] and identifier(prior) == plans["historyId"], "当时可用经验变化")
    names = [v["symbol"] for v in plans["selected"]]
    file = window.path / "shadow-books.json"
    if not file.exists():
        rows = (
            book_window(state / "quotes.sqlite3", names, window.action * 1000, (window.action + 240) * 1000)
            if names
            else []
        )
        frozen(file, {"records": rows, "source": digest(window.path / "books-0.json")})
    evidence = read(file)
    require(evidence["source"] == digest(window.path / "books-0.json"), "首档观察依据发生变化")
    additions = []
    for order in plans["selected"]:
        name = order["symbol"]
        offers = later(evidence["records"], name, window.action)
        first = entry["books"][name]
        if offers[0] and offers[0]["event"] <= first["received"]:
            offers[0] = None
        origin = plans["advice"][name]
        case = assess(
            order,
            (window.action, exit_record["received"]),
            [first, *offers],
            exit_record["books"][name],
            markets[name],
            origin["context"],
            TERMS,
            STEPS,
            PARAMETERS,
        )
        additions.append(case)
    cards, actions = learn(prior + additions, threshold())
    reviews = []
    for item in additions:
        decision = next(r for r in actions if r["id"] == item["id"])
        require(decision["advice"] == plans["advice"][item["symbol"]]["advice"], "事后经验未复现事前建议")
        reviews.append(decision)
    return additions, reviews, cards


def account_results(report, start, end, markets, books):
    duration = (end - start * 1000) / 3600000
    small = {}
    seen = {}
    for name, account in report["wallets"].items():
        key = identifier(account["trades"])
        try:
            value = settle(account, start, markets, books, TERMS)
        except ValueError as error:
            value = {"valid": False, "net": None, "error": str(error)}
        value["sameAs"] = seen.get(key)
        value["perHour"] = value["net"] / duration if value["valid"] else None
        small[name] = value
        seen.setdefault(key, name)
    original = small["原版"]
    for name, account in small.items():
        valid = original["valid"] and account["valid"]
        account["increment"] = account["net"] - original["net"] if valid else None
        account["attributed"] = (
            account["increment"] if (name != "原版" and account["sameAs"] is None) else None
        )
        if account["sameAs"] is not None and account["valid"]:
            ref = small[account["sameAs"]]
            require(ref["valid"] and abs(account["net"] - ref["net"]) < 1e-7, "相同成交重复计算")
    enlarged = []
    prior = {}
    for row in report["scaled"]:
        book = row["account"]
        value = settle_exposure(book, start, end, markets, books, fees(), SPEC["净利润触发"])
        signature = identifier(book["trades"])
        if value["valid"]:
            amount = prior.setdefault(signature, value["net"])
            require(abs(value["net"] - amount) < 1e-7, "相同成交在无强平条件下损益发生变化")
        enlarged.append(
            {
                "rule": row["rule"],
                "leverage": book["leverage"],
                "factor": book["factor"],
                "maintenance": book["maintenance"],
                "notional": book["gross"],
                "margin": book["margin"],
                "skipped": book["skipped"],
                "trades": len(book["trades"]),
                "result": value,
                "execution": signature,
            }
        )
    return small, enlarged


def evaluate(window, state, proxy):
    plans, entry, report = incoming(window, state, proxy)
    due = window.action + SPEC["期限"] * 60
    require(now() >= (due + SPEC["采集秒数"]) * 1000, "尚未到期")
    names = [r["symbol"] for r in plans["selected"]]
    closing = receipt(window, names, state, SPEC["期限"])
    path = window.path / "review.json"
    meta = {
        "plan": KEY,
        "code": digest(Path(__file__)),
        "paper": True,
        "start": window.action,
        "end": closing["received"],
        "accountCredit": 0.0,
        "t": window.t,
    }
    if path.exists():
        old = read(path)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(window.path / f) == v for f, v in old["files"].items()),
            "复盘版本变化",
        )
        return old
    sources = [
        "history.json",
        "minutes.npz",
        "intent.json",
        "orders.json",
        "books-0.json",
        "books-60.json",
        "opening.json",
    ]
    summary = {"valid": False, "error": "首个同步报价缺失", "observations": [], "small": {}, "scaled": []}
    if report["valid"] and closing["received"] is not None:
        markets = {}
        with httpx.Client(proxy=proxy, trust_env=False, timeout=8) as client:
            for name in names:
                markets[name], _ = material(window.path, name, window.action, closing["received"], client)
                sources.append(f"receipts/{name}.json")
        small, scaled = account_results(report, window.action, closing["received"], markets, closing["books"])
        observations, reviews, cards = cases(window, entry, plans, markets, closing, state)
        sources.append("shadow-books.json")
        summary = {
            "valid": True,
            "small": small,
            "scaled": scaled,
            "observations": observations,
            "reviews": reviews,
            "cards": cards,
        }
    files = {name: digest(window.path / name) for name in sources}
    record = {**meta, **summary, "files": files, "known": now()}
    frozen(path, record)
    return record


if __name__ == "__main__":
    _, t, root, proxy = sys.argv
    result = evaluate(Window(int(t)), Path(root), proxy)
    print("已复核", result["valid"], result["known"], [(k, v["net"]) for k, v in result["small"].items()])
    for row in result["scaled"]:
        if row["rule"] == "原版" and row["maintenance"] == 0.05:
            print(
                "名义上限、倍数、成交、净额",
                row["factor"],
                row["leverage"],
                row["notional"],
                row["result"]["net"],
            )
