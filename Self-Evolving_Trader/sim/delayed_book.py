from __future__ import annotations

from .feedback import require
from .margin_quote import enlarged_book, settle_exposure
from .observed_top import first_snapshot


def positions(book):
    return {v["symbol"]: (int(v["side"]), float(v["qty"]), float(v["entry"])) for v in book["trades"]}


def impact(base, new):
    first = positions(base)
    later = positions(new)
    same = first.keys() == later.keys() and all(first[k][:2] == later[k][:2] for k in first)
    if not same:
        return False, None
    change = sum(side * qty * (price - later[k][2]) for k, (side, qty, price) in first.items())
    return True, float(change)


def evaluate_delay(start, first, last, quotes, orders, markets, fees, steps, settings, rule):
    end = last["received"]
    names = [v["symbol"] for v in orders["selected"]]
    require(
        start == orders["at"] and orders["published"] < start * 1000 and end is not None,
        "入场未登记或退出缺价",
    )
    full = (end - start * 1000) / 3600000.0
    require(rule["共同期限"] <= full * 60 < rule["共同期限"] + settings["采集秒数"] / 60, "到期窗口异常")
    versions = {v["factor"]: v for v in orders["variants"] if v["leverage"] == rule["杠杆"]}
    require(set(versions) == set(rule["名义"]) and set(names) == markets.keys(), "原始委托或合约资料缺失")
    outcomes = []
    for size in rule["名义"]:
        for delay in rule["延迟"]:
            at = start + 60 * delay
            if not delay:
                received, book = first_snapshot(
                    quotes, names, start * 1000, settings["年龄"], settings["采集秒数"] * 1000
                )
                require(
                    received is not None and received == first["received"] and first["books"] == book,
                    "按时入场快照差异",
                )
            else:
                received, book = first_snapshot(
                    quotes, names, at * 1000, settings["年龄"], rule["首档秒数"] * 1000
                )
            result = {
                "factor": size,
                "delay": delay,
                "scheduled": at,
                "received": received,
                "hours": full,
                "net": None,
                "increment": None,
                "perHour": None,
                "sameSize": None,
                "entryEffect": None,
                "valid": False,
                "wallet": None,
            }
            outcomes.append(result)
            if received is None:
                result["reason"] = "缺少共同首档"
                continue
            require(received < end, "入场不早于退出")
            wallet = enlarged_book(
                versions[size], orders["decisions"]["原版"], book, fees, steps, rule["维护率"]
            )
            trimmed = {k: (x[0][delay:], x[1][delay:], x[2]) for k, x in markets.items()}
            outcome = settle_exposure(wallet, at, end, trimmed, last["books"], fees, settings["净利润触发"])
            if not delay:
                base = wallet
                original = outcome
            identical, effect = impact(base, wallet)
            result.update(
                wallet=wallet, risk=outcome, valid=outcome["valid"], sameSize=identical, entryEffect=effect
            )
            if not outcome["valid"]:
                result["reason"] = outcome["error"]
                continue
            cash = outcome["net"]
            result.update(net=cash, perHour=cash / full)
            if original["valid"]:
                result["increment"] = cash - original["net"]
                require(
                    wallet["trades"] or base["trades"] or abs(result["increment"]) < 1e-8,
                    "两边空仓却计入变化",
                )
    return outcomes
