from __future__ import annotations

import sys
from pathlib import Path

import httpx
import numpy as np
from forward_public_evaluate import material
from forward_top_trial import ACTION, PRICE, STEPS, TERMS, candles, now, orders
from forward_top_trial import ROOT as LIVE
from pilot_entry_memory import OUTPUT as EVIDENCE
from pilot_entry_memory import SPEC as POLICY
from pilot_entry_memory import later, scene, snapshot, threshold
from pilot_quote_duration import FIRST
from pilot_quote_duration import OUTPUT as MARKET
from pressure_audit import HOME

from sim.entry_memory import advice, identifier, learn
from sim.entry_shadow import assess
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.quote_recheck import book_window
from sim.regime_observation import digest

ROOT = HOME / "entry-followup-169"
PLAN = ROOT.with_suffix(".json")
KEY = "ac88a9e642b64c474f2eb353c9f23915a15b9276008991d4205e148bd179c196"
SPEC = read(PLAN)["design"]


def prior():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == h for k, h in read(PLAN)["inputs"].items()),
        "经验输入变化",
    )
    history = read(EVIDENCE / "cases.json")
    files = read(MARKET / "proof.json")["files"]
    tables = {}
    for case in history:
        name = case["symbol"]
        source = "market/" + name + ".npz"
        if name not in tables:
            require(digest(MARKET / source) == files[source], "历史分钟资料变化")
            with np.load(MARKET / source, allow_pickle=False) as z:
                tables[name] = z["trade"]
        stop = (case["start"] // 1000 - FIRST) // 60 - 1
        case["context"] = scene(name, case["side"], tables[name][max(0, stop - 15) : stop])
    return history


def consult(proxy):
    plan = orders(proxy)
    path = ROOT / "decision.json"
    if not path.exists():
        require(now() < ACTION * 1000, "建议窗口已过")
        history = prior()
        pool, _ = learn(history, threshold())
        items = []
        with httpx.Client(timeout=5, proxy=proxy, trust_env=False) as client:
            for order in plan["selected"]:
                name = order["symbol"]
                bars = candles(client, name, PRICE - 15 * 60, PRICE, False)
                clock = now()
                condition = scene(name, order["side"], bars)
                matches = [
                    v for v in pool if condition and v["context"] == condition and v["available"] <= clock
                ]
                require(len(matches) <= 1, "同一场景的卡片重复")
                card = matches[0] if matches else None
                action = advice(card)
                items.append(
                    {
                        "symbol": name,
                        "context": condition,
                        "raw": bars.tolist(),
                        "observed": clock,
                        "original": order,
                        "advice": action,
                        "reference": card,
                        "applied": False,
                        "reason": "无匹配经验"
                        if not card
                        else "证据不足或有争议"
                        if not action
                        else "仅验证预测，原分组保持冻结",
                    }
                )
        published = now()
        require(plan["published"] <= published < ACTION * 1000, "经验查询未能及时完成")
        frozen(
            path,
            {
                "plan": KEY,
                "orders": digest(LIVE / "orders.json"),
                "proposals": items,
                "issued": published,
                "availableCards": len(pool),
                "history": identifier(history),
                "script": digest(Path(__file__)),
            },
        )
    saved = read(path)
    require(
        saved["plan"] == KEY
        and saved["orders"] == digest(LIVE / "orders.json")
        and saved["issued"] < ACTION * 1000,
        "登记时间异常",
    )
    print("事前经验核对", saved["issued"], [(v["symbol"], v["reason"]) for v in saved["proposals"]])
    return saved


def outcomes(state, proxy):
    history = prior()
    record = consult(proxy)
    require(
        record["history"] == identifier(history) and record["script"] == digest(Path(__file__)),
        "决策依据变化",
    )
    end = SPEC["主评价"]
    require(now() > (end + 90) * 1000, "尚未完成评价")
    initial = read(LIVE / "books-0.json")
    grade = read(LIVE / "grade-60/result.json")
    require(grade["start"] == initial["start"] == ACTION, "时点对齐失败")
    data = ROOT / "quotes.json"
    names = [v["symbol"] for v in record["proposals"]]
    if not data.exists():
        entries = (
            book_window(state / "quotes.sqlite3", names, ACTION * 1000, (ACTION + 240) * 1000)
            if names
            else []
        )
        exits = book_window(state / "quotes.sqlite3", names, end * 1000, (end + 90) * 1000) if names else []
        frozen(data, {"entry": entries, "exit": exits})
    quotes = read(data)
    cases = []
    with httpx.Client(proxy=proxy, trust_env=False, timeout=8) as client:
        for row in record["proposals"]:
            name = row["symbol"]
            first = initial["books"][name]
            after = later(quotes["entry"], name, ACTION)
            if after[0] and after[0]["event"] <= first["received"]:
                after[0] = None
            stamp, book = snapshot(quotes["exit"], [name], end, 90)
            finish = stamp if stamp is not None else (end + 90) * 1000
            m, _ = material(ROOT, name, ACTION, finish, client)
            entry = assess(
                row["original"],
                (ACTION, finish),
                [first, *after],
                book.get(name),
                m,
                row["context"],
                TERMS,
                STEPS,
                POLICY,
            )
            entry["historical"] = False
            entry["known"] = read(ROOT / "receipts" / (name + ".json"))["received"]
            cases.append(entry)
    cards, records = learn(history + cases, threshold())
    trial = {e["id"] for e in cases}
    latest = [r for r in records if r["id"] in trial]
    require(len(latest) == len(cases), "案例去重异常")
    by_context = {tuple(x["context"]): x for x in record["proposals"] if x["context"]}
    for case in cases:
        if case["context"]:
            original = by_context[tuple(case["context"])]
            action = next(r for r in latest if r["id"] == case["id"])
            require(action["advice"] == original["advice"], "事前经验不符")
    frozen(
        ROOT / "results.json",
        {
            "plan": KEY,
            "decision": digest(ROOT / "decision.json"),
            "quotes": digest(data),
            "accountCredit": 0.0,
            "observations": cases,
            "reviews": latest,
            "cards": cards,
        },
    )
    print("独立观察", len(cases), len(cards))


if __name__ == "__main__":
    if sys.argv[1] == "consult":
        consult(sys.argv[2])
    elif sys.argv[1] == "evaluate":
        outcomes(Path(sys.argv[3]), sys.argv[2])
    else:
        raise ValueError("未知操作")
