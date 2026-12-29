from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .feedback import require, stable_sum
from .group_ledger import frozen, read
from .public_marks import settle
from .quote_diagnostics import scenarios
from .regime_observation import digest


def midpoint(quote):
    require(quote["timely"], "盘口超时")
    bid = float(quote["book"]["bids"][0][0])
    ask = float(quote["book"]["asks"][0][0])
    require(0.0 < bid < ask, "报价异常")
    return (bid + ask) / 2


def split_leg(leg, first, last, receipt):
    order = leg["entries"]
    qty = float(order["qty"])
    direction = int(order["side"])
    start = midpoint(first)
    filled = float(order["entry"])
    entry = direction * qty * (filled - start)
    movement, exit_cost = [], []
    for trade in leg["exits"]:
        if trade["time"] == last["received"]:
            mid = midpoint(last)
        else:
            index = (trade["time"] // 1000 - receipt["start"]) // 60 - 1
            require(0 <= index < len(receipt["mark"]), "分钟退出时间不符")
            mid = float(receipt["mark"][index][3])
        movement.append(direction * trade["qty"] * (mid - start))
        exit_cost.append(direction * trade["qty"] * (mid - trade["price"]))
    price = stable_sum(movement)
    exit_value = stable_sum(exit_cost)
    require(abs(qty - stable_sum(v["qty"] for v in leg["exits"])) < 1e-8, "平仓数量差异")
    require(abs(price - entry - exit_value - leg["gross"]) < 1e-7, "成交与价差分解不符")
    require(abs(leg["gross"] - leg["fee"] - leg["funding"] - leg["net"]) < 1e-7, "持仓成本未核平")
    if leg["firstMinuteUnclear"]:
        reason = "首次保护时点未核实"
    elif leg["net"] >= 0:
        reason = "扣费后盈利" if leg["net"] > 0 else "扣费后持平"
    elif leg["gross"] >= 0:
        reason = "交易费及资金费后转亏"
    elif price >= 0:
        reason = "盘口和成交偏差后转亏"
    else:
        reason = "持有期间价格不利"
    return {
        "symbol": leg["symbol"],
        "direction": direction,
        "quantity": qty,
        "movement": price,
        "arrivalCost": entry,
        "departureCost": exit_value,
        "gross": leg["gross"],
        "fees": leg["fee"],
        "funding": leg["funding"],
        "net": leg["net"],
        "ageMs": first["received"] - first["event"],
        "roundTripMs": first["received"] - first["opened"] if "opened" in first else None,
        "spreadBps": float(order["spread_bps"]),
        "targetToBook": direction * qty * (float(order["reference"]) - start),
        "bestMarkNet": leg["maximum"],
        "worstMarkNet": leg["minimum"],
        "exit": leg["exits"][-1]["reason"],
        "reason": reason,
    }


def classes(accounts, original, completed):
    groups = defaultdict(list)
    for name, wallet in accounts.items():
        legs = wallet.get("legs", {})
        signature = tuple(
            sorted(
                (v["symbol"], v["entries"]["side"], v["entries"]["qty"], v["entries"]["entry"])
                for v in legs.values()
            )
        )
        groups[signature if wallet["valid"] else ("未能核实", name)].append(name)
    out = []
    for names in groups.values():
        group = [accounts[k] for k in names]
        observed = group[0]
        valid = all(w["valid"] for w in group)
        if valid:
            require(all(abs(w["net"] - observed["net"]) < 1e-7 for w in group), "相同成交的账户收益不一致")
        paired = valid and accounts[original]["valid"]
        difference = observed["net"] - accounts[original]["net"] if paired else None
        changed = original not in names
        out.append(
            {
                "accounts": names,
                "changed": changed,
                "net": observed["net"] if valid else None,
                "increment": difference,
                "matured": completed and paired,
                "attributed": difference if completed and paired and changed else None,
            }
        )
    return out


def case(folder, minutes, plan, available):
    path = folder / f"grade-{minutes}"
    output = path / "result.json"
    if not output.is_file():
        return None
    outcome = read(output)
    if outcome["finish"] > available:
        return None
    spec = read(plan)["design"]
    require(
        outcome["plan"] == digest(plan) and outcome["minutes"] == minutes and outcome["paper"],
        "非本次研究结果",
    )
    require(all(digest(folder / f) == h for f, h in outcome["sources"].items()), "观察文件摘要变化")
    opening = read(folder / "books-0.json")
    closing = read(folder / f"books-{minutes}.json")
    orders = read(folder / "orders.json")
    intent = read(folder / "intent.json")
    require(opening["orders"] == closing["orders"] == digest(folder / "orders.json"), "订单依据变化")
    if "定价分钟" in spec:
        base = plan.parent / "public-forecast-147.json"
        expected = [h for f, h in read(plan)["inputs"].items() if Path(f).name == base.name]
        require(expected == [digest(base)], "基础规则摘要变化")
        pricing = (spec["时点"] + spec["定价分钟"] * 60) * 1000
        require(
            intent["issued"] < pricing <= orders["published"] < opening["start"] * 1000, "两阶段公布时间异常"
        )
        require(orders["intent"] == digest(folder / "intent.json"), "定价意向发生变化")
        terms = read(base)["design"]
    else:
        require(intent["issued"] < opening["start"] * 1000 <= orders["published"], "意向未提前封存")
        terms = spec
    require(tuple(outcome["accounts"]) == tuple(spec["对照"]), "账户范围发生变化")
    receipts = {q.stem: read(q) for q in (path / "receipts").glob("*.json")}
    last = max([closing["saved"], *[v["received"] for v in receipts.values()]])
    if last > available:
        return None
    market = {name: (v["trade"], v["mark"], v["rates"]) for name, v in receipts.items()}
    instruments = {}
    for name, account in outcome["accounts"].items():
        if not account["valid"]:
            continue
        simulated = settle(opening["accounts"][name], opening["start"], market, closing["books"], terms)
        require(all(account[k] == v for k, v in simulated.items()), "逐笔模拟复验差异")
        for coin, leg in simulated["legs"].items():
            row = split_leg(leg, opening["books"][coin], closing["books"][coin], receipts[coin])
            require(row == instruments.setdefault(coin, row), "相同目标成交变化")
    groups = classes(outcome["accounts"], spec["对照"][0], minutes == 60)
    issues = [
        {
            "symbol": symbol,
            "roundTripMs": row["received"] - row["opened"] if "opened" in row else None,
            "ageMs": row["received"] - row["event"] if row.get("event") else None,
            "error": row.get("error", "盘口未通过时效检查"),
        }
        for symbol, row in closing["books"].items()
        if not row["timely"]
    ]
    return {
        "quoteIssues": issues,
        "paper": True,
        "source": digest(output),
        "start": outcome["start"],
        "minutes": minutes,
        "available": last,
        "target": orders["decisions"],
        "skips": {k: v["skipped"] for k, v in opening["accounts"].items()},
        "legs": instruments,
        "results": groups,
        "closed": minutes == 60 and all(r["matured"] for r in groups),
    }


def evidence(early, final):
    require(early is not None or final is not None, "观察没有结果")
    first = early if early is not None else final
    if early is not None and final is not None:
        require(
            early["start"] == final["start"] and early["target"] == final["target"], "复核时点不属于同一决策"
        )
    held = first["target"]
    mature = bool(final and final["closed"])
    facts = []
    for name in sorted(set((early or {}).get("legs", {})) | set((final or {}).get("legs", {}))):
        a = (early or {}).get("legs", {}).get(name)
        b = (final or {}).get("legs", {}).get(name)
        facts.append(
            {
                "symbol": name,
                "observed": a and a["net"],
                "settled": b and b["net"],
                "earlyCause": a and a["reason"],
                "laterCause": b and b["reason"],
                "reversed": bool(a["net"] * b["net"] < 0) if a and b and mature else None,
                "laterChange": b["net"] - a["net"] if a and b and mature else None,
            }
        )
    return {
        "start": first["start"],
        "original": held["原版"],
        "status": "可供后续复核" if mature else "等待主评价到期或补充证据",
        "decision": "开仓时先核对可成交数量和往返成本，已有仓位按原保护执行。15分钟数据用于检查成本和价格，不提前切换。",
        "alternative": "比较暂缓新仓和继续持有，使用相同报价，保留错过盈利的反例。",
        "reject": "一小时收益反向、没有改变成交、或证据缺失时，不采用15分钟原因作为提前退出依据。",
        "observations": facts,
        "maturedAt": final["available"] if mature else None,
        "effects": final["results"] if mature else [],
    }


def archive(root, available):
    results = []
    for plan, path, t in scenarios(root):
        earlier = case(path, 15, plan, available)
        final = case(path, 60, plan, available)
        if earlier is None and final is None:
            continue
        score = evidence(earlier, final)
        id_key = f"{t}-" + ("-".join(str(d["minutes"]) for d in (earlier, final) if d is not None))
        owner = root / "live/continuation/public-review" / id_key / digest(Path(__file__))[:12]
        item = {
            "plan": digest(plan),
            "code": digest(Path(__file__)),
            "card": score,
            "early": earlier,
            "main": final,
        }
        frozen(owner / "results.json", item)
        results.append(
            {
                "file": str(owner / "results.json"),
                "sha256": digest(owner / "results.json"),
                "maturedAt": score["maturedAt"],
            }
        )
    return results
