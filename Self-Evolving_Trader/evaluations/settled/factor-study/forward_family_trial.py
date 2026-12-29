from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from forward_family_context import KEY, NAMES, SPEC, Window, history, resolve, verify
from forward_margin_history import SPEC as BASE
from forward_margin_orders import fees, plans, quote_order
from forward_public_evaluate import material
from forward_public_inputs import now
from pilot_confirm_ticket import STEPS, ideal, number

from sim.entry_memory import identifier
from sim.family_signal import request_candidates
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.margin_quote import enlarged_book, settle_exposure, sized_orders
from sim.observed_top import first_snapshot
from sim.quote_recheck import book_window
from sim.regime_observation import digest


def candidates(forecast, prepared):
    return {
        k: request_candidates(NAMES, targets, prepared["data"]["warnings"], prepared["terms"], 23.52)
        for k, targets in forecast["weights"].items()
    }


def build(proposals, prepared, market):
    targets = {}
    terms = prepared["terms"]
    for label, (names, denied) in proposals.items():
        allowed = []
        excluded = denied.copy()
        for n, weight in names.items():
            tick = market[n]
            item, issue = ideal(
                n, number(weight), number(tick["trade"][-1][3]), number(tick["mark"][-1][3]), terms[n]
            )
            if item:
                allowed.append(item)
            else:
                excluded[n] = issue
        allowed.sort(key=lambda r: (-round(abs(float(r["weight"])), 10), r["symbol"]))
        for r in allowed[2:]:
            excluded[r["symbol"]] = "未进入前两位"
        chosen = allowed[:2]
        sized = sized_orders(chosen, terms, [(SPEC["杠杆"], SPEC["名义倍数"])], SPEC["资金"], STEPS)[0]
        require(len(NAMES) == len(chosen) + len(excluded), "合约数量不同")
        targets[label] = {"small": chosen, "size": sized, "excluded": excluded}
    return targets


def rehearsal(window):
    prepared = history(window)
    record = read(window.path / "orders.json")
    proposals = candidates(verify(window), prepared)
    require(window.t == SPEC["历史复核"], "不是历史演练范围")
    missing = set(proposals["36"][0]) - record["evidence"].keys()
    if missing:
        print("只核对已有合约，不补写过去定价", len(missing))
        return
    result = build(proposals, prepared, record["evidence"])
    require(result["56"]["small"] == record["selected"], "先前定价复核有误")
    print("既有报价覆盖", [(k, len(profile["small"])) for k, profile in result.items()])


def price(window, proxy):
    root = resolve(window)
    require(window.t in SPEC["时点"], "历史复算禁止作为新决策")
    forecast = verify(window)
    prepared = history(window)
    standard = plans(window, proxy)
    proposals = candidates(forecast, prepared)
    target = root / "orders.json"
    if not target.exists():
        require(window.price * 1000 <= now() < window.action * 1000, "已过预登记时间")
        market = standard["evidence"].copy()
        more = [(n, w, prepared["terms"][n]) for n, w in proposals["36"][0].items() if n not in market]
        if more:
            with (
                httpx.Client(proxy=proxy, timeout=6, trust_env=False) as client,
                ThreadPoolExecutor(max_workers=3) as pool,
            ):
                for n, _, _, evidence in pool.map(lambda r: quote_order(client, window, r), more):
                    market[n] = evidence
        report = build(proposals, prepared, market)
        require(report["56"]["small"] == standard["selected"], "复现的原始订单不同")
        issued = now()
        require(
            issued < window.action * 1000
            and all(window.price * 1000 <= item["received"] <= issued for item in market.values()),
            "成交前定价迟到",
        )
        frozen(
            target,
            {
                "plan": KEY,
                "paper": True,
                "time": issued,
                "start": window.action,
                "profiles": report,
                "market": market,
                "forecast": digest(root / "forecast.json"),
                "reference": digest(window.path / "orders.json"),
                "script": digest(Path(__file__)),
            },
        )
    result = read(target)
    require(
        result["script"] == digest(Path(__file__))
        and result["plan"] == KEY
        and result["paper"]
        and result["forecast"] == digest(root / "forecast.json")
        and result["reference"] == digest(window.path / "orders.json")
        and standard["published"] <= result["time"] < window.action * 1000,
        "事前记录变化",
    )
    require(build(proposals, prepared, result["market"]) == result["profiles"], "复核数量不一致")
    return result


def quotes(window, names, state, delay):
    path = resolve(window) / f"books-{delay}.json"
    start = (window.action + delay * 60) * 1000
    period = BASE["采集秒数"] * 1000
    if not path.exists():
        require(now() >= start, "尚未到期")
        rows = book_window(state / "quotes.sqlite3", names, start, start + period) if names else []
        first, _ = first_snapshot(rows, names, start, BASE["年龄"], period)
        require(first is not None or now() >= start + period, "等待共同报价")
        frozen(
            path,
            {
                "start": start,
                "rows": [r for r in rows if first is None or r[1] <= first],
                "first": first,
                "saved": now(),
            },
        )
    receipt = read(path)
    stamp, books = first_snapshot(receipt["rows"], names, start, BASE["年龄"], period)
    require(
        receipt["start"] == start
        and receipt["first"] == stamp
        and (stamp is None or stamp <= receipt["saved"]),
        "开平仓报价时点错误",
    )
    return stamp, books


def signature(wallet):
    return identifier(
        sorted(
            [
                [v[k] for k in ("symbol", "side", "qty", "entry", "stop", "fee", "snapshot")]
                for v in wallet["trades"]
            ]
        )
    )


def evaluate(window, state, proxy):
    root = resolve(window)
    decision = price(window, proxy)
    output = root / "report.json"
    signed = {
        "plan": KEY,
        "paper": True,
        "start": window.action,
        "orders": digest(root / "orders.json"),
        "script": digest(Path(__file__)),
    }
    if output.exists():
        result = read(output)
        require(
            all(result[k] == v for k, v in signed.items())
            and all(digest(root / f) == v for f, v in result["files"].items()),
            "已归档结果变化",
        )
        return result
    names = sorted({order["symbol"] for spec in decision["profiles"].values() for order in spec["small"]})
    opened, first = quotes(window, names, state, 0)
    finish, closing = quotes(window, names, state, SPEC["评价分钟"])
    files = {n: digest(root / n) for n in ("books-0.json", "books-60.json")}
    ready = opened is not None and finish is not None
    accounts = []
    if ready:
        markets = {}
        with httpx.Client(proxy=proxy, trust_env=False, timeout=8) as client:
            for name in names:
                markets[name], key = material(root, name, window.action, finish, client)
                files[f"receipts/{name}.json"] = key
        for mm in SPEC["维护率"]:
            branches = {}
            for family, case in decision["profiles"].items():
                book = enlarged_book(case["size"], names, first, fees(), STEPS, mm)
                evaluation = settle_exposure(
                    book, window.action, finish, markets, closing, fees(), BASE["净利润触发"]
                )
                branches[family] = {"wallet": book, "execution": signature(book), "value": evaluation}
            old, new = branches["56"], branches["36"]
            changed = old["execution"] != new["execution"]
            complete = all(r["value"]["valid"] for r in branches.values())
            gain = new["value"]["net"] - old["value"]["net"] if complete else None
            require(changed or not complete or abs(gain) < 1e-7, "相同成交出现贡献")
            accounts.append(
                {"mm": mm, "accounts": branches, "valid": complete, "changed": changed, "increment": gain}
            )
    result = {
        **signed,
        "ready": ready,
        "entry": opened,
        "finish": finish,
        "accounts": accounts,
        "files": files,
        "known": now(),
    }
    frozen(output, result)
    return result


if __name__ == "__main__":
    _, phase, t, folder, server = sys.argv
    instant = Window(int(t))
    if phase == "check":
        rehearsal(instant)
    elif phase == "price":
        record = price(instant, server)
        print(
            "双系统价格已冻结",
            record["time"],
            [(k, [r["symbol"] for r in v["small"]]) for k, v in record["profiles"].items()],
        )
    elif phase == "settle":
        r = evaluate(instant, Path(folder), server)
        print(
            "持仓信号核验",
            r["ready"],
            [(k["mm"], k["valid"], k["changed"], k["increment"]) for k in r["accounts"]],
        )
    else:
        raise ValueError("观察时点不明确")
