from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from pilot_quote_duration import FIRST, STEPS, TERMS, ideal, number
from pilot_quote_duration import OUTPUT as DATA
from pressure_audit import HOME

from sim.entry_memory import ACTIONS, EvidenceRule, learn
from sim.entry_shadow import assess
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.observed_top import first_snapshot
from sim.quote_recheck import book_window
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "entry-evidence-168"
PLAN = OUTPUT.with_suffix(".json")
KEY = "37e0b3b25b192aac2fc93d658c88103145466318c7e3c3698800e26417f6d319"
SPEC = read(PLAN)["design"]


def threshold():
    return EvidenceRule(SPEC["阈值"], SPEC["暂停差"], SPEC["强支持"], SPEC["强差"])


def scene(name, side, prices):
    if len(prices) != 15 or not np.isfinite(prices).all():
        return None
    change = side * (float(prices[-1, 3]) - float(prices[0, 0]))
    trend = "顺向" if change > 0 else "反向" if change < 0 else "持平"
    return [name, side, "限价", SPEC["决策周期"], trend, "第161轮最优报价", "80 USDT"]


def context(state, query):
    path = OUTPUT / "quotes.json"
    if not path.exists():
        rows = {}
        for subject in query:
            stamp = subject["decision"] + 900
            names = sorted(subject["selected"])
            rows[str(stamp)] = (
                book_window(state / "quotes.sqlite3", names, stamp * 1000, (stamp + 240) * 1000)
                if names
                else []
            )
        frozen(path, rows)
    return read(path)


def snapshot(rows, names, start, length):
    return first_snapshot(rows, names, start * 1000, SPEC["年龄"], length * 1000)


def later(rows, name, start):
    return [snapshot(rows, [name], start + m * 60, 60)[1].get(name) for m in range(1, 4)]


def branches(record, frame, market, extension):
    t = record["decision"]
    start = t + 900
    active = record["selected"]
    if not active:
        return []
    quotes = extension[str(start)]
    opening, books = snapshot(quotes, active, start, 90)
    require(opening == record.get("quote"), "原始决策报价发生变化")
    index = (start - FIRST) // 60
    data = []
    for name in active:
        bars, marks, rates = market[name]
        weight = number(frame["signals"][str(t)][name])
        order, issue = ideal(
            name, weight, number(bars[index - 2, 3]), number(marks[index - 2, 3]), frame["rules"][name]
        )
        require(order is not None and issue is None, "原始候选不可复算")
        first = books.get(name)
        next_quotes = later(quotes, name, start)
        if first and next_quotes[0] and next_quotes[0]["event"] <= first["received"]:
            next_quotes[0] = None
        where = start + SPEC["观测分钟"] * 60
        stamp, close = snapshot(frame["books"][str(t + 3600)], [name], where, 90)
        scenario = scene(name, order["side"], bars[index - 15 : index])
        case = assess(
            order,
            (start, stamp if stamp is not None else (where + 90) * 1000),
            [first, *next_quotes],
            close.get(name),
            (bars[index:], marks[index:], rates),
            scenario,
            TERMS,
            STEPS,
            SPEC,
        )
        case["historical"] = True
        case["rationale"] = "模拟入场复核，不进入收益账本"
        if opening is not None:
            prior = next((r for r in record["positions"]["trades"] if r["symbol"] == name), None)
            actual = case["paths"][ACTIONS[0]]
            require(actual["filled"] == bool(prior), "原版成交覆盖异常")
            if prior:
                require(
                    actual["trade"]["entry"] == prior["entry"] and actual["trade"]["qty"] == prior["qty"],
                    "原版价量变化",
                )
        data.append(case)
    return data


def main(state):
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == h for k, h in read(PLAN)["inputs"].items()), "资料修改"
    )
    prior = read(DATA / "proof.json")
    require(all(digest(DATA / f) == h for f, h in prior["files"].items()), "原始行情归档变化")
    meta = {
        "plan": KEY,
        "script": digest(Path(__file__)),
        "engine": digest(Path("sim/entry_shadow.py")),
        "memory": digest(Path("sim/entry_memory.py")),
    }
    if (OUTPUT / "proof.json").exists():
        verified = read(OUTPUT / "proof.json")
        require(all(verified[k] == v for k, v in meta.items()), "算法版本变化")
        require(all(digest(OUTPUT / f) == h for f, h in verified["files"].items()), "归档校验失败")
        print("已核验", OUTPUT)
        return
    history = read(DATA / "cohorts.json")
    source = read(DATA / "market.json")
    extension = context(state, history)
    market = {}
    for name in source["symbols"]:
        with np.load(DATA / "market" / (name + ".npz"), allow_pickle=False) as z:
            market[name] = z["trade"], z["mark"], z["rates"].tolist()
    cases = [e for record in history for e in branches(record, source, market, extension)]
    require(len(cases) == len({r["id"] for r in cases}), "同一挂单重复归因")
    cards, actions = learn(cases, threshold())
    require(len(cards) <= len(cases) and all(r["accountCredit"] == 0 for r in cases), "影子盈利被计入")
    for name, items in [("cases", cases), ("cards", cards), ("decisions", actions)]:
        frozen(OUTPUT / (name + ".json"), items)
    table = []
    for item in cases:
        for method, v in item["paths"].items():
            profile = [
                item["id"],
                item["start"],
                item["symbol"],
                item["side"],
                method,
                v["limit"],
                int(v["filled"]),
                v["reason"],
                v["net"],
                item["risk"],
            ]
            first = item["paths"][ACTIONS[0]]
            delta = (v["net"] - first["net"]) / item["risk"] if item["complete"] else None
            table.append([*profile, delta, 0])
    labels = [
        "事件",
        "时间",
        "合约",
        "方向",
        "方法",
        "限价",
        "成交",
        "原因",
        "净额",
        "风险金额",
        "相对原单R",
        "计入账户",
    ]
    write_csv(OUTPUT / "alternatives.csv", labels, table)
    files = {
        n: digest(OUTPUT / n)
        for n in ("quotes.json", "cards.json", "cases.json", "decisions.json", "alternatives.csv")
    }
    summary = {
        "plans": len(cases),
        "variants": len(table),
        "complete": sum(int(x["complete"]) for x in cases),
        "cards": len(cards),
        "eligible": sum(v["advice"] is not None for v in actions),
        "missed": sum(not x["paths"][ACTIONS[0]]["filled"] for x in cases if x["complete"]),
        "accountCredit": 0,
    }
    frozen(OUTPUT / "proof.json", {**meta, "files": files, "summary": summary})
    print(summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
