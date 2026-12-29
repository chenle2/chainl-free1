from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from forward_margin_history import KEY, ROOT, SPEC, Window, history
from forward_public_inputs import NAMES, candles, now
from forward_public_signal import combine_tape
from forward_top_trial import STEPS, TERMS, selection
from pilot_confirm_ticket import ideal, number
from pilot_entry_followup import ROOT as FOLLOW
from pilot_entry_followup import prior
from pilot_entry_memory import scene, threshold

from sim.entry_memory import advice, identifier, learn
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.margin_quote import enlarged_book, sized_orders
from sim.observed_top import allocate, first_snapshot
from sim.quote_recheck import book_window
from sim.regime_observation import digest


def versions():
    return {"phase": digest(Path(__file__)), "sizing": digest(Path("sim/margin_quote.py"))}


def fees():
    return {
        **TERMS,
        "预算": SPEC["账户"],
        "日损": SPEC["日损"],
        "交易费": SPEC["费率基点"],
        "滑点": SPEC["滑点基点"],
        "止损": SPEC["保护"],
    }


def previous(window, stamp):
    history_items = prior()
    follow = read(FOLLOW / "results.json")
    require(
        follow["decision"] == digest(FOLLOW / "decision.json") and follow["accountCredit"] == 0,
        "入场依据变化",
    )
    history_items.extend(follow["observations"])
    files = {}
    for t in SPEC["时点"]:
        if t >= window.t:
            break
        file = ROOT / str(t) / "review.json"
        if not file.exists():
            continue
        r = read(file)
        if r["known"] > stamp:
            continue
        require(r["paper"] is True and r["accountCredit"] == 0 and r["plan"] == KEY, "早期记录不符")
        files[str(t)] = digest(file)
        history_items.extend(r["observations"])
    require(all(v["known"] <= stamp for v in history_items), "经验尚未到期")
    return history_items, files


def decide(window, proxy):
    prepared = history(window)
    path = window.path / "intent.json"
    minute = window.path / "minutes.npz"
    if not path.exists():
        require(window.observe * 1000 <= now() < window.price * 1000, "不在预测时段")
        if not minute.exists():
            with httpx.Client(proxy=proxy, timeout=6, trust_env=False) as client:
                current = combine_tape(client, window.t - 3600, window.observe)
            np.savez_compressed(minute, bars=current)
        with (
            np.load(window.path / "previous.npz", allow_pickle=False) as old,
            np.load(minute, allow_pickle=False) as current,
        ):
            result = selection(window.t, prepared["data"], old["bars"], current["bars"])
        issued = now()
        require(
            issued < window.price * 1000 and list(result["predictions"]) == SPEC["分组"], "预测时间或策略错误"
        )
        frozen(
            path,
            {
                "t": window.t,
                "plan": KEY,
                "paper": True,
                "code": versions(),
                "issued": issued,
                "selection": result,
                "history": digest(window.path / "history.json"),
                "minutes": digest(minute),
            },
        )
    decision = read(path)
    require(
        decision["plan"] == KEY
        and decision["code"] == versions()
        and decision["t"] == window.t
        and window.observe * 1000 <= decision["issued"] < window.price * 1000
        and decision["minutes"] == digest(minute)
        and decision["history"] == digest(window.path / "history.json"),
        "信号未能复核",
    )
    return prepared, decision


def quote_order(client, window, request):
    name, weight, rule = request
    trade = candles(client, name, window.price - 900, window.price, False)
    mark = candles(client, name, window.price - 60, window.price, True)
    order, reason = ideal(name, number(weight), number(trade[-1, 3]), number(mark[-1, 3]), rule)
    return name, order, reason, {"trade": trade.tolist(), "mark": mark.tolist(), "received": now()}


def plans(window, proxy):
    prepared, intent = decide(window, proxy)
    path = window.path / "orders.json"
    if not path.exists():
        require(window.price * 1000 <= now() < window.action * 1000, "定价时点不符")
        records, history_refs = previous(window, intent["issued"])
        cards, _ = learn(records, threshold())
        frame = prepared["data"]
        terms = prepared["terms"]
        requests = []
        skipped = {}
        for name, weight, block in zip(NAMES, frame["targets"][-1], frame["warnings"], strict=True):
            if name not in terms:
                skipped[name] = "缺少规则"
            elif weight < 0 and block:
                skipped[name] = "快速下跌"
            elif 23.52 * abs(weight) < float(terms[name]["notional"]):
                skipped[name] = "原始金额不足"
            else:
                requests.append((name, weight, terms[name]))
        orders = []
        evidence = {}
        with (
            httpx.Client(timeout=6, trust_env=False, proxy=proxy) as client,
            ThreadPoolExecutor(max_workers=4) as pool,
        ):
            for name, order, error, bars in pool.map(lambda x: quote_order(client, window, x), requests):
                evidence[name] = bars
                if order:
                    orders.append(order)
                else:
                    skipped[name] = error
        orders.sort(key=lambda r: (-round(abs(float(r["weight"])), 10), r["symbol"]))
        for r in orders[2:]:
            skipped[r["symbol"]] = "顺位超过两笔"
        orders = orders[:2]
        names = [r["symbol"] for r in orders]
        require(len(names) + len(skipped) == len(NAMES), "候选记录缺失")
        advice_rows = {}
        for item in orders:
            name = item["symbol"]
            context = scene(name, item["side"], np.asarray(evidence[name]["trade"]))
            options = [
                c for c in cards if context and c["context"] == context and c["available"] <= intent["issued"]
            ]
            require(len(options) <= 1, "重复经验")
            card = options[0] if options else None
            advice_rows[name] = {"context": context, "card": card, "advice": advice(card), "applied": False}
        choices = {
            label: [n for n in names if values[NAMES.index(n)] > 0]
            for label, values in intent["selection"]["predictions"].items()
        }
        sized = sized_orders(orders, terms, SPEC["仓位"], SPEC["账户"], STEPS)
        issued = now()
        require(issued < window.action * 1000, "定价截止已过")
        frozen(
            path,
            {
                "at": window.action,
                "plan": KEY,
                "paper": True,
                "published": issued,
                "selected": orders,
                "decisions": choices,
                "skipped": skipped,
                "evidence": evidence,
                "variants": sized,
                "advice": advice_rows,
                "historyRefs": history_refs,
                "historyId": identifier(records),
                "intent": digest(window.path / "intent.json"),
                "code": versions(),
            },
        )
    data = read(path)
    require(
        data["at"] == window.action
        and data["plan"] == KEY
        and data["code"] == versions()
        and data["paper"] is True
        and window.price * 1000 <= data["published"] < window.action * 1000
        and data["intent"] == digest(window.path / "intent.json"),
        "意向未通过时间核对",
    )
    require(
        all(window.price * 1000 <= v["received"] <= data["published"] for v in data["evidence"].values()),
        "定价资料时间有误",
    )
    require(
        sized_orders(data["selected"], prepared["terms"], SPEC["仓位"], SPEC["账户"], STEPS)
        == data["variants"],
        "仓位预算变化",
    )
    return data


def receipt(window, names, state, minutes):
    require(minutes in (0, SPEC["期限"]), "评价时间未登记")
    start = (window.action + 60 * minutes) * 1000
    duration = 1000 * SPEC["采集秒数"]
    path = window.path / f"books-{minutes}.json"
    if not path.exists():
        require(now() >= start, "尚未到期")
        rows = book_window(state / "quotes.sqlite3", names, start, start + duration) if names else []
        ts, books = first_snapshot(rows, names, start, SPEC["年龄"], duration)
        require(ts is not None or now() >= start + duration, "等待首个共同报价")
        frozen(
            path,
            {
                "plan": KEY,
                "start": start,
                "received": ts,
                "saved": now(),
                "books": books,
                "names": sorted(names),
                "records": [r for r in rows if ts is None or r[1] <= ts],
            },
        )
    item = read(path)
    t, books = first_snapshot(item["records"], names, start, SPEC["年龄"], duration)
    require(
        item["plan"] == KEY
        and item["names"] == sorted(names)
        and item["start"] == start
        and t == item["received"]
        and books == item["books"]
        and (t is None or t <= item["saved"]),
        "报价记录不符",
    )
    return item


def incoming(window, state, proxy):
    data = plans(window, proxy)
    names = [r["symbol"] for r in data["selected"]]
    quote = receipt(window, names, state, 0)
    wallets = {}
    scaled = []
    if quote["received"] is not None:
        wallets = allocate(data, quote["books"], TERMS, STEPS)
        for sized in data["variants"]:
            for mm in SPEC["维持率"]:
                for rule, allowed in data["decisions"].items():
                    account = enlarged_book(sized, allowed, quote["books"], fees(), STEPS, mm)
                    scaled.append({"rule": rule, "account": account})
    result = {
        "plan": KEY,
        "paper": True,
        "orders": digest(window.path / "orders.json"),
        "books": digest(window.path / "books-0.json"),
        "code": versions(),
        "wallets": wallets,
        "scaled": scaled,
        "valid": quote["received"] is not None,
    }
    frozen(window.path / "opening.json", result)
    return data, quote, result


if __name__ == "__main__":
    _, phase, stamp, folder, address = sys.argv
    w = Window(int(stamp))
    if phase == "decide":
        prepared, record = decide(w, address)
        print("信号已冻结", record["issued"], len(record["selection"]["predictions"]))
    elif phase == "plan":
        packet = plans(w, address)
        print(
            "已核对意向",
            packet["published"],
            packet["decisions"],
            {n: v["advice"] for n, v in packet["advice"].items()},
        )
    elif phase == "open":
        _, top, report = incoming(w, Path(folder), address)
        print(
            "首档",
            top["received"],
            [(k, v["gross"]) for k, v in report["wallets"].items()],
            [
                (row["account"]["factor"], row["account"]["gross"])
                for row in report["scaled"]
                if row["rule"] == "原版"
            ],
        )
    else:
        raise ValueError("未知阶段")
