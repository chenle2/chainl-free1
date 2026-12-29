from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from forward_public_evaluate import material
from forward_public_inputs import NAMES, candles, now
from forward_public_signal import combine_tape, predict
from forward_top_context import HOME, KEY, ROOT, SPEC, T, verify
from pilot_confirm_ticket import STEPS, ideal, number

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.observed_top import allocate, first_snapshot
from sim.public_marks import settle
from sim.quote_recheck import book_window
from sim.regime_observation import digest
from sim.relative_entry import observe

OBSERVE = T + SPEC["观察分钟"] * 60
PRICE = T + SPEC["定价分钟"] * 60
ACTION = T + SPEC["执行分钟"] * 60
TERMS = read(HOME / "public-forecast-147.json")["design"]


def selection(t, context, history, minutes):
    baseline = predict(t, context, history, minutes)
    full = np.concatenate([history, minutes], axis=0)
    last = full[: 25 * 60].reshape(25, 60, len(NAMES), 5)
    close = np.vstack([last[:, -1, :, 0], np.full(len(NAMES), np.nan)])
    opening = np.vstack([last[:, SPEC["观察分钟"] - 1, :, 0], full[-1, :, 0]])
    shape = close.shape
    movement = observe(
        close,
        opening,
        np.broadcast_to(context["days"], shape),
        np.broadcast_to(context["spot"], shape),
        24,
        20,
    )
    targets = np.array(context["targets"])
    require(targets.shape == shape, "信号和前序分钟数不匹配")
    for i, weight in enumerate(targets[-1]):
        if weight and movement.ready[-1, i]:
            row = dict(zip(baseline["fields"], baseline["values"][i], strict=True))
            require(
                abs(movement.relative[-1, i] * np.sign(weight) - row["相对价格1"] / row["日内波动率"]) < 1e-7,
                "合约偏离计算不一致",
            )
    groups = baseline["predictions"]
    delayed = (~movement.blocked(targets, SPEC["门槛"], 1)[-1]).astype(float).tolist()
    turn = (~movement.blocked(targets, SPEC["门槛"], 8)[-1]).astype(float).tolist()
    baseline["predictions"] = dict(
        zip(SPEC["对照"], [groups["原版"], groups["仅反向"], delayed, turn], strict=True)
    )
    baseline["relative"] = [
        float(v) if ok else None for v, ok in zip(movement.relative[-1], movement.ready[-1], strict=True)
    ]
    return baseline


def check_program():
    return {
        f: digest(Path(f)) for f in ("sim/observed_top.py", "sim/relative_entry.py", "sim/public_marks.py")
    }


def freeze(proxy):
    history = verify()
    target = ROOT / "intent.json"
    minute = ROOT / "minutes.npz"
    if not target.exists():
        require(OBSERVE * 1000 <= now() < PRICE * 1000, "第一阶段决策未处于窗口内")
        with httpx.Client(timeout=6, trust_env=False, proxy=proxy) as client:
            current = combine_tape(client, T - 3600, OBSERVE)
        np.savez_compressed(minute, bars=current)
        with np.load(ROOT / "previous.npz", allow_pickle=False) as old:
            result = selection(T, history["data"], old["bars"], current)
        issued = now()
        require(issued < PRICE * 1000, "第一阶段决策超时")
        frozen(
            target,
            {
                "t": T,
                "action": ACTION,
                "paper": True,
                "plan": KEY,
                "issued": issued,
                "selection": result,
                "history": digest(ROOT / "history.json"),
                "minutes": digest(minute),
                "program": digest(Path(__file__)),
                "sources": check_program(),
            },
        )
    intent = read(target)
    require(
        intent["plan"] == KEY
        and intent["program"] == digest(Path(__file__))
        and intent["sources"] == check_program(),
        "第一阶段程序变化",
    )
    require(
        OBSERVE * 1000 <= intent["issued"] < PRICE * 1000
        and intent["history"] == digest(ROOT / "history.json")
        and intent["minutes"] == digest(minute),
        "第一阶段输入变化",
    )
    return intent, history


def orders(proxy):
    intent, history = freeze(proxy)
    target = ROOT / "orders.json"
    if not target.exists():
        require(PRICE * 1000 <= now() < ACTION * 1000, "未处于定价窗口")
        data = history["data"]
        reasons = {}
        requests = []
        for name, score, warning in zip(NAMES, data["targets"][-1], data["warnings"], strict=True):
            rule = history["terms"].get(name)
            if not rule:
                reasons[name] = "合约资料缺失"
            elif warning and score < 0:
                reasons[name] = "快速下跌风险"
            elif 23.52 * abs(score) < float(rule["notional"]):
                reasons[name] = "金额不足"
            else:
                requests.append((name, score, rule))

        def price(item):
            name, score, rule = item
            trade = candles(client, name, PRICE - 60, PRICE, False)[-1, 3]
            mark = candles(client, name, PRICE - 60, PRICE, True)[-1, 3]
            quote, reason = ideal(name, number(score), number(trade), number(mark), rule)
            return name, quote, reason

        selected = []
        with (
            httpx.Client(timeout=5, proxy=proxy, trust_env=False) as client,
            ThreadPoolExecutor(max_workers=4) as pool,
        ):
            for name, quote, reason in pool.map(price, requests):
                if quote:
                    selected.append(quote)
                else:
                    reasons[name] = reason
        selected.sort(key=lambda v: (-round(abs(float(v["weight"])), 10), v["symbol"]))
        for item in selected[2:]:
            reasons[item["symbol"]] = "顺位超过两笔"
        selected = selected[:2]
        names = [item["symbol"] for item in selected]
        choices = {
            label: [name for name in names if mask[NAMES.index(name)] > 0]
            for label, mask in intent["selection"]["predictions"].items()
        }
        require(len(names) + len(reasons) == len(NAMES), "标的记录不完整")
        published = now()
        require(published < ACTION * 1000, "第二阶段意向迟到")
        frozen(
            target,
            {
                "at": ACTION,
                "published": published,
                "plan": KEY,
                "intent": digest(ROOT / "intent.json"),
                "paper": True,
                "selected": selected,
                "decisions": choices,
                "reasons": reasons,
            },
        )
    order = read(target)
    require(order["intent"] == digest(ROOT / "intent.json") and order["plan"] == KEY, "意向依据变化")
    require(intent["issued"] < PRICE * 1000 <= order["published"] < ACTION * 1000, "计划公布时点不合规")
    return order


def observe_book(state, minutes, proxy):
    require(minutes == 0 or minutes in SPEC["窗口"], "评价窗口无效")
    planned = orders(proxy)
    due = ACTION + minutes * 60
    path = ROOT / f"books-{minutes}.json"
    if minutes:
        initial = observe_book(state, 0, proxy)
        names = {t["symbol"] for w in initial["accounts"].values() for t in w["trades"]}
    else:
        names = {i["symbol"] for i in planned["selected"]}
    length = SPEC["采集秒数"] * 1000
    if not path.exists():
        require(due * 1000 <= now(), "评价尚未到期")
        rows = book_window(state / "quotes.sqlite3", names, due * 1000, due * 1000 + length) if names else []
        at, books = first_snapshot(rows, names, due * 1000, SPEC["年龄"], length)
        require(at is not None, "尚无符合时间条件的同步报价")
        accounts = {} if minutes else allocate(planned, books, TERMS, STEPS)
        frozen(
            path,
            {
                "start": due,
                "saved": now(),
                "paper": True,
                "plan": KEY,
                "orders": digest(ROOT / "orders.json"),
                "names": sorted(names),
                "records": [r for r in rows if r[1] <= at],
                "received": at,
                "books": books,
                "accounts": accounts,
            },
        )
    result = read(path)
    require(result["orders"] == digest(ROOT / "orders.json") and result["start"] == due, "盘口依据变化")
    at, books = first_snapshot(result["records"], names, due * 1000, SPEC["年龄"], length)
    require(at == result["received"] and books == result["books"], "首次有效报价核对失败")
    if not minutes:
        require(allocate(planned, books, TERMS, STEPS) == result["accounts"], "入场成交复核失败")
    return result


def evaluate(state, minutes, proxy):
    require(minutes in SPEC["窗口"], "仅复核预设时点")
    initial = observe_book(state, 0, proxy)
    end = observe_book(state, minutes, proxy)
    root = ROOT / f"grade-{minutes}"
    finish = end["received"]
    records = {}
    files = {
        f: digest(ROOT / f)
        for f in (
            "history.json",
            "intent.json",
            "minutes.npz",
            "orders.json",
            "books-0.json",
            f"books-{minutes}.json",
        )
    }
    with httpx.Client(timeout=8, trust_env=False, proxy=proxy) as client:
        for name in end["names"]:
            records[name], signature = material(root, name, ACTION, finish, client)
            files[f"grade-{minutes}/receipts/{name}.json"] = signature
    results = {}
    hours = (finish - ACTION * 1000) / 3600000
    original = initial["accounts"]["原版"]
    for label, wallet in initial["accounts"].items():
        try:
            out = settle(wallet, ACTION, records, end["books"], TERMS)
        except ValueError as error:
            out = {"valid": False, "error": str(error), "net": None}
        out["changed"] = wallet["trades"] != original["trades"]
        out["perHour"] = out["net"] / hours if out["valid"] else None
        results[label] = out
    base = results["原版"]
    for value in results.values():
        eligible = value["valid"] and base["valid"]
        value["increment"] = value["net"] - base["net"] if eligible else None
        require(value["changed"] or not eligible or abs(value["increment"]) < 1e-9, "相同成交出现贡献")
    result = {
        "start": ACTION,
        "finish": finish,
        "minutes": minutes,
        "hours": hours,
        "plan": KEY,
        "paper": True,
        "sources": files,
        "accounts": results,
        "code": digest(Path(__file__)),
        "engine": digest(Path("sim/public_marks.py")),
    }
    frozen(root / "result.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("freeze", "order", "quote", "grade", "verify"))
    cli.add_argument("--state", type=Path)
    cli.add_argument("--minutes", type=int, default=0)
    cli.add_argument("--proxy")
    args = cli.parse_args()
    if args.action == "freeze":
        decision, _ = freeze(args.proxy)
        print("判断", decision["issued"], decision["selection"]["training"])
    elif args.action == "order":
        quote = orders(args.proxy)
        print("意向", quote["published"], quote["decisions"])
    elif args.action == "quote":
        book = observe_book(args.state, args.minutes, args.proxy)
        print("报价", book["received"], {k: v["gross"] for k, v in book["accounts"].items()})
    else:
        if args.action == "verify":
            require((ROOT / f"grade-{args.minutes}/result.json").is_file(), "尚无结算")
        result = evaluate(args.state, args.minutes, args.proxy)
        print("复核", result["hours"], {k: v["net"] for k, v in result["accounts"].items()})
