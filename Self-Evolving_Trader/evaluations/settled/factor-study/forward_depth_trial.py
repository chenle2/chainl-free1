from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from forward_margin_history import SPEC as DECISION
from forward_margin_history import Window, history
from forward_margin_orders import fees, plans
from forward_public_inputs import now
from forward_top_trial import STEPS, TERMS
from pilot_depth_budget import SPEC as DEPTH
from pilot_partial_depth import SPEC as EXIT
from pressure_audit import HOME

from sim.depth_budget import adapt_order_set, visible_samples
from sim.entry_memory import identifier
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.margin_quote import enlarged_book
from sim.observed_top import first_snapshot
from sim.partial_exit import partial_exit, quote_sequence
from sim.quote_recheck import book_window
from sim.regime_observation import digest

OUTPUT = HOME / "forward-depth-186"
PLAN = OUTPUT.with_suffix(".json")
KEY = "8c64703b779d0c3d51a68d5f4bf5ba3654ab289e33057397dc0f769ce78a0182"
SPEC = read(PLAN)["design"]
ROOT = Path("evaluations/live/forward-depth-186")


def verify(window):
    require(
        digest(PLAN) == KEY and all(digest(Path(p)) == h for p, h in read(PLAN)["inputs"].items()),
        "第186轮输入变化",
    )
    require(
        SPEC["时点"] == DECISION["时点"] and window.t in SPEC["时点"] and SPEC["实盘"] is False,
        "观察时间错误",
    )


def alternatives(raw, history_data, stamp, rows):
    sizes = {}
    for item in raw["selected"]:
        name = item["symbol"]
        sizes[name] = visible_samples(rows, item, stamp, DEPTH)
    profiles = []
    for version in raw["variants"]:
        if version["factor"] != SPEC["名义上限"]:
            continue
        for mode in SPEC["方案"]:
            proposed = adapt_order_set(
                version, raw["selected"], history_data["terms"], sizes, mode, DEPTH, STEPS
            )
            profiles.append({"mode": mode, "orders": proposed})
    require(len(profiles) == 2 * len(SPEC["方案"]), "对照仓位不完整")
    return profiles, {k: len(v) for k, v in sizes.items()}


def presize(window, state, proxy):
    verify(window)
    record = plans(window, proxy)
    path = ROOT / str(window.t) / "decision.json"
    source = history(window)
    price = window.price * 1000
    names = [r["symbol"] for r in record["selected"]]
    if not path.exists():
        require(price <= now() < window.action * 1000, "仓位尚未登记或已过期")
        quotes = (
            book_window(state / "quotes.sqlite3", names, price - 1000 * DEPTH["观察秒"], price)
            if names
            else []
        )
        policies, counts = alternatives(record, source, price, quotes)
        time = now()
        require(record["published"] <= time < window.action * 1000, "仓位计算迟到")
        frozen(
            path,
            {
                "plan": KEY,
                "paper": True,
                "script": digest(Path(__file__)),
                "orders": digest(window.path / "orders.json"),
                "quotes": quotes,
                "counts": counts,
                "profiles": policies,
                "time": time,
                "action": window.action,
            },
        )
    packet = read(path)
    require(
        packet["plan"] == KEY
        and packet["orders"] == digest(window.path / "orders.json")
        and packet["script"] == digest(Path(__file__)),
        "前置输入变化",
    )
    require(
        record["published"] <= packet["time"] < window.action * 1000
        and all(r[1] < price for r in packet["quotes"]),
        "先后次序错误",
    )
    profiles, counts = alternatives(record, source, price, packet["quotes"])
    require(packet["profiles"] == profiles and packet["counts"] == counts, "无法复现候选仓位")
    return record, packet


def data_at(window, state, record):
    review = read(window.path / "review.json")
    require(
        review["valid"]
        and review["paper"]
        and all(digest(window.path / k) == h for k, h in review["files"].items()),
        "原始模拟未通过核对",
    )
    opening = read(window.path / "opening.json")
    pricing = read(window.path / "books-0.json")
    due = read(window.path / "books-60.json")
    require(
        opening["valid"] and pricing["received"] is not None and due["received"] == review["end"],
        "入场或到期价格不齐",
    )
    names = [r["symbol"] for r in record["selected"]]
    path = ROOT / str(window.t) / "exit.json"
    start = (window.action + DECISION["期限"] * 60) * 1000
    length = EXIT["期限秒"] * 1000
    require(now() > start + length, "等待报价时段还未完成")
    if not path.exists():
        rows = book_window(state / "quotes.sqlite3", names, start, start + length) if names else []
        frozen(path, {"quotes": rows, "source": digest(window.path / "books-60.json")})
    saved = read(path)
    rows = saved["quotes"]
    first, books = first_snapshot(rows, names, start, EXIT["时效毫秒"], length)
    require(
        first == review["end"]
        and books == due["books"]
        and saved["source"] == digest(window.path / "books-60.json"),
        "首档结算记录不同",
    )
    series = {
        name: quote_sequence(rows, name, b, start, EXIT["时效毫秒"], length) for name, b in books.items()
    }
    market = {}
    for name in names:
        f = read(window.path / "receipts" / (name + ".json"))
        market[name] = (f["trade"], f["mark"], f["rates"])
    return opening, pricing, series, first, market


def account(plan, mm, rule, record, opening, quotes):
    base = plan["orders"]
    if not plan["mode"]:
        small = opening["wallets"][rule]
        return {
            **small,
            "leverage": base["leverage"],
            "factor": base["factor"],
            "margin": small["gross"] / base["leverage"],
            "maintenance": mm,
        }
    wallet = enlarged_book(base, record["decisions"][rule], quotes, fees(), STEPS, mm)
    if plan["mode"] == 1:
        matched = [
            r["account"]
            for r in opening["scaled"]
            if r["rule"] == rule
            and all(r["account"][k] == wallet[k] for k in ("leverage", "factor", "maintenance"))
        ]
        require(len(matched) == 1 and matched[0] == wallet, "固定仓位不匹配")
    return wallet


def evaluate(window, state, proxy, client):
    record, packet = presize(window, state, proxy)
    base = ROOT / str(window.t)
    path = base / "results.json"
    original = window.path / "review.json"
    versions = {
        "script": digest(Path(__file__)),
        "decision": digest(base / "decision.json"),
        "reference": digest(original),
        "plan": KEY,
    }
    if path.exists():
        r = read(path)
        require(
            all(r[k] == v for k, v in versions.items())
            and all(digest(base / k) == v for k, v in r["files"].items()),
            "独立观察发生变化",
        )
        return r
    opened, initial, series, first, market = data_at(window, state, record)
    files = {"exit.json": digest(base / "exit.json")}
    for name, samples in series.items():
        tape, marks, rates = market[name]
        until = samples[-1]["received"]
        if until // 60000 * 60 > window.action + 60 * len(marks):
            from forward_public_evaluate import material

            updated, identity = material(base, name, window.action, until, client)
            for current, prior in zip(updated[:2], (tape, marks), strict=True):
                np.testing.assert_array_equal(current[: len(prior)], prior)
            require([r for r in updated[2] if r[0] <= first] == rates, "资金费观察发生变化")
            market[name] = updated
            files["receipts/" + name + ".json"] = identity
    rows = []
    outcomes = {}
    for version in packet["profiles"]:
        mode = version["mode"]
        for mm in SPEC["保证金率"]:
            for rule in DECISION["分组"]:
                wallet = account(version, mm, rule, record, opened, initial["books"])
                for share in SPEC["比例"]:
                    config = fees() if mode else TERMS
                    result = partial_exit(
                        wallet, window.action, market, series, first, config, DECISION["净利润触发"], share
                    )
                    key = identifier([wallet["trades"], share, config["日损"]])
                    if result["valid"]:
                        prior = outcomes.setdefault(key, result["net"])
                        require(abs(prior - result["net"]) < 1e-7, "相同成交重复计入")
                    rows.append(
                        {
                            "mode": mode,
                            "leverage": wallet["leverage"],
                            "mm": mm,
                            "rule": rule,
                            "share": share,
                            "proposed": len(version["orders"]["orders"]),
                            "gross": wallet["gross"],
                            "margin": wallet["margin"],
                            "trades": len(wallet["trades"]),
                            "skipped": wallet["skipped"],
                            "identity": key,
                            "result": result,
                        }
                    )
    frozen(
        path,
        {**versions, "paper": True, "start": window.action, "files": files, "known": now(), "rows": rows},
    )
    return read(path)


if __name__ == "__main__":
    import httpx

    _, stage, t, source, address = sys.argv
    instant = Window(int(t))
    if stage == "plan":
        _, r = presize(instant, Path(source), address)
        print("深度仓位已登记", r["time"], r["counts"])
    elif stage == "evaluate":
        with httpx.Client(proxy=address, trust_env=False, timeout=8) as web:
            r = evaluate(instant, Path(source), address, web)
        print(
            "已核验",
            len(r["rows"]),
            [
                (v["mode"], v["trades"], v["result"]["net"])
                for v in r["rows"]
                if v["rule"] == "原版" and v["leverage"] == 2 and v["mm"] == 0.05 and v["share"] == 1
            ],
        )
    else:
        raise ValueError("未知阶段")
