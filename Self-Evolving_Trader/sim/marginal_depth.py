from __future__ import annotations

import argparse
import math
from pathlib import Path

from microstructure.watch import atomic_json
from .attribution import midpoint
from .basket import utc
from .group_ledger import read
from .live_table import write
from .loss_attribution import books
from .loss_diagnostics import series
from .trader_outcomes import adjust, liquidation_value, prices_at
from .trader_view import known_positions


def compare_symbol(name, old, new, cash, fees, early, last):
    direction = "bids" if old > 0 else "asks"
    units = old - new
    if old * new < 0 or old * units <= 0 or abs(new) > abs(old) + 1.0e-9:
        raise ValueError("只比较同一方向的减仓动作")
    quote = last[name][direction]
    old_cash = liquidation_value({name: old}, last, fees)
    kept_cash = liquidation_value({name: new}, last, fees)
    later = old_cash - kept_cash
    effect = cash - later
    before = midpoint(early)
    end = midpoint(last[name])
    move = units * (before - end)
    return dict(
        name=name,
        prior=old,
        after=new,
        reduction=abs(units),
        best=float(quote[0][0]),
        capacity=float(quote[0][1]),
        earlier=cash / units,
        later=later / units,
        timing=move,
        execution=effect - move,
        increment=effect,
    )


def explanation(folder, aligned, live, account, card):
    at = card["meta"]["decision_time"]
    stop = card["meta"]["first_end"]
    if stop - at != 3600:
        return None
    requested = card["decision"]
    option = requested["choice"]
    if option not in ("half", "exit", "focus"):
        return None
    previous, _ = known_positions(account["trades"], account["positions"], at)
    allocations = next(r for r in account["forecasts"] if r["boundary"] == at)
    allocation = allocations.get("allocation") or {}
    volume = allocation.get("volume") if allocation.get("rate") else None
    snapshots = prices_at(aligned, live / "post-depth", card["market_context"]["scope"], at)
    final = books(folder.parent, stop)
    fees = account["scenario"]["costs"]
    paths = card["counterfactual"]["options"]
    if option not in paths or "defer" not in paths:
        return None
    coins = []
    for symbol, qty in previous.items():
        if abs(qty) < 1.0e-10 or (option == "focus" and symbol not in requested["vulnerable"]):
            continue
        change = adjust({symbol: qty}, option, [symbol], snapshots, fees, volume, at)
        if change is None:
            continue
        held, paid, _, count, _ = change
        if count != 1:
            raise ValueError("减仓动作的交易笔数错误")
        movement = compare_symbol(symbol, qty, held[symbol], -paid, fees, snapshots[symbol]["book"], final)
        coins.append(movement)
    marginal = math.fsum(v["increment"] for v in coins)
    timing = math.fsum(v["timing"] for v in coins)
    deferred = paths["defer"]["delta"]
    combined = paths[option]["delta"]
    if not coins or abs(deferred + marginal - combined) > 1.0e-6:
        raise ValueError("延续原仓位和局部减仓的差额与总额不一致")
    return dict(
        stamp=at,
        card_id=card["card_id"],
        delta=combined,
        keep=deferred,
        marginal=marginal,
        timing=timing,
        execution=marginal - timing,
        coins=coins,
    )


def analyze(live, original, aligned, output):
    output.mkdir(parents=True, exist_ok=True)
    records = read(live / "experience/index.json")
    available = {}
    events = []
    for label, path in series(live, original, aligned):
        uid = label + "." + path.name
        state = read(path / "paper.json")
        data = read(live / "experience" / (uid + ".json"))
        if data["through"] != records["through"]:
            raise ValueError("经验卡和成交记录的终点不同")
        for card in data["cards"]:
            if card["meta"]["source"] != "事前记录":
                continue
            if card["meta"]["model"] != state["model"]:
                raise ValueError("原账户与经验卡不匹配")
            review = explanation(path, aligned, live, state, card)
            if review is None:
                continue
            available[card["card_id"]] = review
            for leg in review["coins"]:
                events.append(
                    [
                        uid,
                        utc(review["stamp"]),
                        card["decision"]["action"],
                        leg["name"],
                        leg["prior"],
                        leg["after"],
                        leg["reduction"],
                        leg["best"],
                        leg["capacity"],
                        leg["earlier"],
                        leg["later"],
                        leg["timing"],
                        leg["execution"],
                        leg["increment"],
                    ]
                )
    write(
        output / "marginal.csv",
        [
            "账户",
            "开始 UTC",
            "动作",
            "合约",
            "期初持仓",
            "减仓后持仓",
            "减少数量",
            "期末一档价",
            "期末一档数量",
            "提前平仓有效价",
            "期末边际有效价",
            "中间价时点影响",
            "执行成本差",
            "相对持有净差",
        ],
        events,
    )
    result = dict(through=records["through"], samples=len(available), legs=len(events), cards=available)
    atomic_json(output / "index.json", result)
    print(
        utc(records["through"]),
        len(available),
        len(events),
        math.fsum(x["marginal"] for x in available.values()),
    )
    return result


def main():
    cli = argparse.ArgumentParser()
    for name in ("live", "original", "aligned", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    a = cli.parse_args()
    analyze(a.live, a.original, a.aligned, a.output)


if __name__ == "__main__":
    main()
