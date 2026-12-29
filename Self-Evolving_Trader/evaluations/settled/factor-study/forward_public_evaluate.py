from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from forward_public_books import record
from forward_public_inputs import KEY, ROOT, SPEC, VENUES, candles, check, now, request
from forward_public_signal import freeze, predict, verified

from microstructure.funding import read_rates
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.public_marks import settle
from sim.regime_observation import digest


def material(root, name, start, finish, client):
    folder = root / "receipts"
    f = folder / (name + ".json")
    if not f.exists():
        till = finish // 60000 * 60
        mark = candles(client, name, start, till, True)
        trade = candles(client, name, start, till, False)
        params = {"symbol": name, "startTime": start * 1000, "endTime": finish, "limit": 100}
        replies = request(client, VENUES["perp"] + "/fundingRate", params)
        rates = read_rates(replies, {name}, start * 1000, finish + 1)
        require(len({r[1] for r in rates}) == len(rates), "重复资金费")
        frozen(
            f,
            {
                "symbol": name,
                "start": start,
                "finish": finish,
                "mark": mark.tolist(),
                "trade": trade.tolist(),
                "rates": [v[1:] for v in rates],
                "received": now(),
            },
        )
    item = read(f)
    require(item["symbol"] == name and item["start"] == start and item["finish"] == finish, "结算记录错位")
    return (item["trade"], item["mark"], item["rates"]), digest(f)


def validate(t, minutes):
    check(t)
    verified(t)
    area = ROOT / str(t)
    entry = read(area / "intent.json")
    history = read(area / "history.json")
    require(
        entry["history"] == digest(area / "history.json")
        and history["archive"] == digest(area / "history.npz"),
        "行情记录变化",
    )
    with (
        np.load(area / "history.npz", allow_pickle=False) as prior,
        np.load(area / "minutes.npz", allow_pickle=False) as last,
    ):
        result = predict(t, history["data"], prior["bars"], last["bars"])
    np.testing.assert_allclose(result["scores"], entry["selection"]["scores"], atol=1e-10, rtol=0)
    require(result["predictions"] == entry["selection"]["predictions"], "复算决策不一致")
    report = read(area / f"grade-{minutes}" / "result.json")
    require(report["plan"] == KEY and report["paper"] and report["minutes"] == minutes, "复核来源异常")
    require(all(digest(area / k) == h for k, h in report["sources"].items()), "评价输入变化")
    original = read(area / "books-0.json")
    closing = read(area / f"books-{minutes}.json")
    for label, account in original["accounts"].items():
        data = {}
        for order in account["trades"]:
            name = order["symbol"]
            stored = read(area / f"grade-{minutes}" / "receipts" / (name + ".json"))
            data[name] = stored["trade"], stored["mark"], stored["rates"]
        current = report["accounts"][label]
        if current["net"] is None:
            require(not current["valid"], "缺少成交结果")
            continue
        repeat = settle(account, original["start"], data, closing["books"], SPEC)
        require(all(current[k] == v for k, v in repeat.items()), "账本复核失败")
    return report


def evaluate(t, minutes, proxy):
    check(t)
    require(minutes in SPEC["评价分钟"], "评价时点错误")
    area = ROOT / str(t)
    root = area / f"grade-{minutes}"
    if (root / "result.json").is_file():
        return validate(t, minutes)
    intent = freeze(t, proxy)
    original = read(area / "books-0.json")
    orders = read(area / "orders.json")
    require(
        original["orders"] == digest(area / "orders.json")
        and orders["intent"] == digest(area / "intent.json"),
        "开仓意向记录变化",
    )
    require(
        original["start"] == intent["action"] and original["plan"] == KEY and original["paper"], "批次不一致"
    )
    closing = record(t, minutes, proxy)
    start = original["start"]
    finish = max([closing["start"] * 1000, *[v["received"] for v in closing["books"].values()]])
    require(finish > start * 1000, "结算提前")
    names = sorted({v["symbol"] for w in original["accounts"].values() for v in w["trades"]})
    inputs = [
        "history.json",
        "sources.json",
        "history.npz",
        "minutes.npz",
        "intent.json",
        "orders.json",
        "books-0.json",
        f"books-{minutes}.json",
    ]
    proof = {f: digest(area / f) for f in inputs}
    with (
        httpx.Client(timeout=7, proxy=proxy, trust_env=False) as client,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        records = list(pool.map(lambda n: material(root, n, start, finish, client), names))
    market = {}
    for name, (data, signature) in zip(names, records, strict=True):
        market[name] = data
        proof[f"grade-{minutes}/receipts/{name}.json"] = signature
    accounts = {}
    hours = (finish / 1000 - start) / 3600
    for label, wallet in original["accounts"].items():
        try:
            outcome = settle(wallet, start, market, closing["books"], SPEC)
        except ValueError as e:
            outcome = {"valid": False, "error": str(e), "net": None}
        outcome["perHour"] = outcome["net"] / hours if outcome["valid"] else None
        outcome["changed"] = wallet["trades"] != original["accounts"][SPEC["对照"][0]]["trades"]
        accounts[label] = outcome
    control = accounts[SPEC["对照"][0]]
    for result in accounts.values():
        result["increment"] = result["net"] - control["net"] if result["valid"] and control["valid"] else None
        if not result["changed"] and result["increment"] is not None:
            require(abs(result["increment"]) < 1e-8, "成交相同而净额不同")
    frozen(
        root / "result.json",
        {
            "plan": KEY,
            "paper": True,
            "minutes": minutes,
            "start": start,
            "finish": finish,
            "hours": hours,
            "accounts": accounts,
            "sources": proof,
            "code": digest(Path(__file__)),
            "engine": digest(Path("sim/public_marks.py")),
        },
    )
    return validate(t, minutes)


if __name__ == "__main__":
    t, minutes = int(sys.argv[1]), int(sys.argv[2])
    result = validate(t, minutes) if sys.argv[3] == "verify" else evaluate(t, minutes, sys.argv[3])
    print(
        "模拟复核",
        minutes,
        result["hours"],
        {k: [v["valid"], v["changed"], v["net"], v["increment"]] for k, v in result["accounts"].items()},
    )
