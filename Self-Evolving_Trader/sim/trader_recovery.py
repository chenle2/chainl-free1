from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math

from . import paper
from .attribution import midpoint
from .group_ledger import read
from .loss_attribution import books
from .rate_live import set_budget
from .trader_outcomes import HOUR, adjust, liquidation_value, prices_at, path_report
from .trader_view import known_positions


@lru_cache(maxsize=240)
def market(folder, stamp):
    path = folder / "events" / str(stamp)
    if not (path / "decision.json").is_file():
        return None
    snapshot = read(path / "market.json")
    signal = read(path / "decision.json")
    payment = read(path / "funding.json")
    if (
        not all(r["boundary"] == stamp for r in (snapshot, signal, payment))
        or signal["issued_ms"] >= stamp * 1000
    ):
        raise ValueError("原始市场截面和信号的时间不一致")
    return snapshot, signal, payment


def restore_target(original, equity, allocation, event):
    budget = 0.98 * min(equity, equity if allocation.get("reinvest") else allocation["capital"])
    if budget <= 0:
        raise ValueError("资金不足")
    target = {}
    blocked = {}
    for symbol, q in original.items():
        price = event["quotes"][symbol][0]
        value = q * price
        cap = min(0.25 * budget, 0.0025 * allocation["volume"][symbol])
        target[symbol] = min(cap, max(value, -cap))
        if abs(value) > cap + 1.0e-6:
            blocked[symbol] = abs(value) - cap
    total = math.fsum(abs(v) for v in target.values())
    return {s: v / max(total, budget) for s, v in target.items()}, blocked


def roll(folder, model, owner, stamp, until, base_equity, units, original, rejoin, first_pnl):
    book = paper.new_account(model, owner, stamp)
    cost = book["scenario"]["costs"]
    initial = liquidation_value(units, books(folder.parent, stamp), cost)
    cash = base_equity - initial
    for coin, pos in book["positions"].items():
        pos["qty"] = units[coin]
    reference = base_equity
    total_fees = 0.0
    total_funding = 0.0
    trade_count = 0
    track = [first_pnl]
    caps = {}
    restored_at = None
    for at in range(stamp, until, HOUR):
        frozen = market(folder.parent, at)
        if frozen is None:
            return None
        event, signal, payment = frozen
        allocation = deepcopy(signal["targets"][folder.name])
        book["mark"] = dict(nav={"account": reference - book["capital"]})
        if rejoin and at == stamp and not allocation["due"]:
            requested, caps = restore_target(
                original, reference, dict(allocation, capital=book["capital"]), event
            )
            allocation.update(weights=requested, due=True)
        set_budget(book, dict(allocation=allocation), event["quotes"])
        if book["invalid"]:
            return None
        debits = paper.charge(book, payment["rows"])
        total_funding += math.fsum(debits.values())
        if allocation["due"]:
            for symbol, pos in book["positions"].items():
                if not pos["qty"] and not allocation["weights"][symbol]:
                    continue
                tick = event["entries"][symbol]
                if tick["book"]["E"] < at * 1000 or tick["time"] >= (at + 120) * 1000:
                    raise ValueError("恢复时点的调仓盘口无效")
                trade = paper.managed_fill(
                    pos,
                    symbol,
                    allocation,
                    tick["book"],
                    tick["rules"],
                    book["scenario"]["notional"],
                    cost,
                    tick["time"],
                )
                if trade:
                    total_fees += trade["fee"]
                    trade_count += 1
        positions = {s: v["qty"] for s, v in book["positions"].items()}
        if at == stamp:
            restored_at = dict(
                total=trade_count,
                fees=total_fees,
                gross=math.fsum(abs(positions[s]) * midpoint(event["entries"][s]["book"]) for s in positions),
            )
        exit_value = liquidation_value(positions, books(folder.parent, at + HOUR), cost)
        reference = cash + math.fsum(v["cash"] for v in book["positions"].values()) + exit_value
        if reference <= 0:
            return None
        track.append(first_pnl + reference - base_equity)
    return track, total_fees, total_funding, trade_count, caps, restored_at


def follow_up(folder, aligned, extra, state, model, rows, plan, first, extended, end):
    begin = plan["scene"]["stamp"]
    next_at = begin + HOUR
    if next_at >= end or not (folder.parent / "events").is_dir():
        return {}
    entries = prices_at(aligned, extra, plan["scene"]["scope"], begin)
    old, _ = known_positions(state["trades"], state["positions"], begin)
    prior, _ = known_positions(state["trades"], state["positions"], next_at)
    projected = next(x["allocation"] for x in state["forecasts"] if x["boundary"] == begin)
    nav = state["capital"] + math.fsum(p["net"] for p in rows if p["end"] <= next_at)
    baseline = extended["scheduled"]["net"]
    output = {}
    for key, ticket in first.items():
        units = prior
        if key != "scheduled":
            details = adjust(
                old,
                key,
                plan["scene"]["vulnerable"],
                entries,
                state["scenario"]["costs"],
                projected["volume"],
                begin,
            )
            if details is None:
                continue
            units = details[0]
        try:
            result = roll(
                folder,
                model,
                state["model"],
                next_at,
                end,
                nav + ticket["delta"],
                units,
                prior,
                any(abs(units[name] - prior[name]) > 1.0e-10 for name in units),
                ticket["net"],
            )
        except ValueError as e:
            if "深度不足" in str(e) and key != "scheduled":
                continue
            raise
        if result is None:
            continue
        series, fees, funding, n, restrictions, restored = result
        if key == "scheduled":
            correct = 0.0
            for step, p in enumerate(r for r in rows if begin <= r["start"] and r["end"] <= end):
                correct += p["net"]
                if not math.isclose(series[step], correct, abs_tol=1.0e-6):
                    raise ValueError(f"{folder.name} 原策略恢复复算差额 {series[step] - correct}")
            if not math.isclose(series[-1], baseline, abs_tol=1.0e-6):
                raise ValueError("恢复实验的对照累计净值不一致")
        stats = path_report(
            series, baseline, fees + ticket["fees"], n + ticket["orders"], None, funding + ticket["funding"]
        )
        output[key] = dict(**stats, caps=restrictions, restored=restored)
    if output and "scheduled" not in output:
        raise ValueError("缺少恢复实验的对照结果")
    return output
