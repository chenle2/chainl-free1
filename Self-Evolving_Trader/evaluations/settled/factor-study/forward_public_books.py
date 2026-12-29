from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from forward_public_inputs import KEY, NAMES, ROOT, SPEC, candles, check, now
from forward_public_signal import freeze, verified
from pilot_confirm_ticket import STEPS, ideal, price_order
from pilot_order_policy import number
from pilot_public_book import depth

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.regime_observation import digest


def validate_window(start):
    require(start * 1000 <= now() < (start + SPEC["采集秒数"]) * 1000, "已超出本次盘口观测区间")


def common(t, client, proxy):
    source = verified(t)
    intent = freeze(t, proxy)
    base = ROOT / str(t)
    record = base / "orders.json"
    action = intent["action"]
    if not record.exists():
        validate_window(action)
        history = read(base / "history.json")["data"]
        pending = []
        reasons = {}
        for name, weight, warning in zip(NAMES, history["targets"][-1], history["warnings"], strict=True):
            rules = source["rules"].get(name)
            message = None
            if not rules:
                message = "交易规则不齐"
            elif weight < 0 and warning:
                message = "快速下跌风险"
            elif abs(weight) * 23.52 < float(rules["notional"]):
                message = "目标金额不足"
            if message:
                reasons[name] = message
            else:
                pending.append((name, weight, rules))

        def prepare(item):
            name, weight, terms = item
            price = candles(client, name, action - 60, action, False)[-1, 3]
            mark = candles(client, name, action - 60, action, True)[-1, 3]
            order, issue = ideal(name, number(weight), number(price), number(mark), terms)
            return name, order, issue

        candidates = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for name, order, issue in pool.map(prepare, pending):
                if issue:
                    reasons[name] = issue
                else:
                    candidates.append(order)
        candidates.sort(key=lambda r: (-round(abs(float(r["weight"])), 10), r["symbol"]))
        for omitted in candidates[2:]:
            reasons[omitted["symbol"]] = "原始顺位超出两笔"
        selected = candidates[:2]
        masks = intent["selection"]["predictions"]
        names = [v["symbol"] for v in selected]
        decisions = {key: [s for s in names if flags[NAMES.index(s)] > 0.0] for key, flags in masks.items()}
        require(len(reasons) + len(selected) == len(NAMES), "未覆盖全部标的")
        validate_window(action)
        frozen(
            record,
            {
                "intent": digest(base / "intent.json"),
                "paper": True,
                "plan": KEY,
                "script": digest(Path(__file__)),
                "selected": selected,
                "decisions": decisions,
                "reasons": reasons,
                "published": now(),
                "at": action,
            },
        )
    orders = read(record)
    require(
        orders["intent"] == digest(base / "intent.json") and orders["script"] == digest(Path(__file__)),
        "意向或程序变化",
    )
    require(
        intent["issued"] < action * 1000 <= orders["published"] < (action + SPEC["采集秒数"]) * 1000,
        "意向迟到",
    )
    return orders


def sample(client, names, start, issued):
    validate_window(start)
    requests = [("perp", name, start) for name in sorted(set(names))]
    with ThreadPoolExecutor(max_workers=4) as pool:
        saved = list(pool.map(lambda q: depth(client, q), requests))
    records = {}
    for row in saved:
        valid = row["timely"] and row["opened"] >= issued and int(row["event"]) >= issued
        row["timely"] = valid and row["received"] < (start + SPEC["采集秒数"]) * 1000
        records[row["symbol"]] = row
    return records


def account(orders, books):
    require(float(STEPS["cost"]) == SPEC["交易费"] and float(STEPS["slip"]) == SPEC["滑点"], "费用方案不符")
    common = {}
    for candidate in orders["selected"]:
        name = candidate["symbol"]
        trade, error = price_order(candidate, books[name], SPEC["止损"])
        common[name] = (trade, error)
    answer = {}
    for policy, allowed in orders["decisions"].items():
        positions = []
        skipped = {}
        for name, (trade, reason) in common.items():
            if name not in allowed:
                skipped[name] = "预先暂停新仓"
                continue
            if reason:
                skipped[name] = reason
                continue
            order_risk = number(trade["loss_at_stop"]) + sum(number(v["loss_at_stop"]) for v in positions)
            if order_risk > number(SPEC["日损"]):
                skipped[name] = "合并预计损失超限"
                continue
            require(number(trade["notional"]) <= number(SPEC["单笔"]), "单笔金额超限")
            positions.append(trade)
        total = sum(float(v["notional"]) for v in positions)
        require(total <= SPEC["总额"] and len(positions) <= 2, "合计名义额度超限")
        answer[policy] = {"trades": positions, "skipped": skipped, "gross": total, "initial": SPEC["预算"]}
    require(
        all(
            {item["symbol"] for item in v["trades"]} <= set(orders["decisions"][k]) for k, v in answer.items()
        ),
        "过滤后新增了未授权目标",
    )
    return answer


def record(t, minutes, proxy):
    check(t)
    require(minutes == 0 or minutes in SPEC["评价分钟"], "评价时点未指定")
    root = ROOT / str(t)
    start = t + (SPEC["执行分钟"] + minutes) * 60
    output = root / f"books-{minutes}.json"
    if not output.exists():
        validate_window(start)
        with httpx.Client(proxy=proxy, timeout=6, trust_env=False) as client:
            orders = common(t, client, proxy)
            names = [v["symbol"] for v in orders["selected"]]
            if not minutes:
                time.sleep(0.45)
            books = sample(client, names, start, max(start * 1000, orders["published"]))
            accounts = account(orders, books) if not minutes else {}
        frozen(
            output,
            {
                "paper": True,
                "plan": KEY,
                "script": digest(Path(__file__)),
                "orders": digest(root / "orders.json"),
                "start": start,
                "saved": now(),
                "books": books,
                "accounts": accounts,
            },
        )
    entry = read(output)
    require(
        entry["orders"] == digest(root / "orders.json") and entry["script"] == digest(Path(__file__)),
        "封存的执行记录变化",
    )
    print(
        "公开盘口",
        entry["start"],
        {k: v["timely"] for k, v in entry["books"].items()},
        {k: [v["gross"], v["skipped"]] for k, v in entry["accounts"].items()},
        flush=True,
    )
    return entry


if __name__ == "__main__":
    stamp, minutes, proxy = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    record(stamp, minutes, proxy)
