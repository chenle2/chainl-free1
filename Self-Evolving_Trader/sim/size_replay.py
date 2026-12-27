from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

from microstructure.watch import atomic_json
from . import book_receipt
from .basket import utc
from .net_rate import rate_summary
from .paper import charge, closing_books, funding_rates, last_quotes, managed_fill, new_account, record_hour
from .rate_live import set_budget
from .reconcile import check, recompute


def opening(state, orders):
    for item in orders:
        p = state["positions"][item["symbol"]]
        if p["fills"]:
            raise ValueError("缺少初始成交中间状态")
        p["qty"] = item["quantity"]
        p["entry"] = item["price"]
        p["fees"] = item["fee"]
        p["cash"] = -p["entry"] * p["qty"] - p["fees"]
        p["realized"] = -p["fees"]
        p["fills"] = 1
        state["trades"].append(item)


def resize(root, folder, state, decision, reinvest):
    boundary = decision["boundary"]
    plan = deepcopy(decision["allocation"])
    plan.update(weights=dict(plan["requested"]), due=plan["scheduled"], restore=False, reinvest=reinvest)
    set_budget(state, dict(allocation=plan), last_quotes(root, boundary))
    if "preserve_units" not in decision["allocation"]:
        plan.pop("preserve_units", None)
    if not plan["due"]:
        return
    scenario = state["scenario"]
    for s, pos in state["positions"].items():
        if not plan["weights"][s] and not pos["qty"]:
            continue
        path = book_receipt.location(folder, boundary, s)
        if not path.is_file():
            raise ValueError(f"{utc(boundary)} {s} 缺少相同时间的成交盘口")
        snapshot = json.loads(path.read_text())
        book_receipt.validate(snapshot, boundary, s, snapshot["time"])
        if not boundary * 1000 <= snapshot["time"] < (boundary + 121) * 1000:
            raise ValueError("调仓报价时点不一致")
        order = managed_fill(
            pos,
            s,
            plan,
            snapshot["book"],
            snapshot["rules"],
            scenario["notional"],
            scenario["costs"],
            snapshot["time"],
        )
        if order:
            state["trades"].append(order)


def replay(root, name, original, model, reinvest):
    folder = root / name
    first = original["first"]
    state = new_account(model, original["model"], first)
    recorded = {f["boundary"]: f for f in original["forecasts"]}
    captured = original.get("books_since", original["next"])
    events = original["hours"]
    if not events or any(row["invalid"] for row in events):
        raise ValueError("需要连续且已完成的模拟时段")
    end = events[-1]["end"]
    record_hour(state, first, {}, books={})
    for stamp in range(first, end, 3600):
        previous = {s: p["qty"] for s, p in state["positions"].items()}
        if stamp < captured:
            initial = [t for t in original["trades"] if stamp * 1000 <= t["ts"] < (stamp + 3600) * 1000]
            if stamp != first and (initial or recorded[stamp]["allocation"]["due"]):
                raise ValueError("缺少同一时刻调仓依据")
            opening(state, initial)
        elif original.get("valuation_sources", {}).get(str(stamp), {}).get("missed_rebalance"):
            proposal = recorded[stamp]["allocation"]
            if proposal["due"] or any(
                stamp * 1000 <= row["ts"] < (stamp + 3600) * 1000 for row in original["trades"]
            ):
                raise ValueError("被标注为跳过的调仓实际存在成交或执行指令")
            audit = json.loads((root / "depth" / "observed" / f"{stamp}.json").read_text())
            if name not in audit["not_rebalanced"] or name not in audit["recovered"]:
                raise ValueError("缺少跳过调仓的实际记录")
        else:
            resize(root, folder, state, recorded[stamp], reinvest)
        held = {s: p["qty"] for s, p in state["positions"].items()}
        payments = funding_rates(root, stamp, stamp + 60)
        if set(recorded[stamp]["due"]).difference(s for s, _, _, _ in payments):
            raise ValueError("缺少结算资金费率")
        for s, position in state["positions"].items():
            position["qty"] = previous[s]
        charge(state, payments)
        for s, position in state["positions"].items():
            position["qty"] = held[s]
        record_hour(state, stamp + 3600, {}, books=closing_books(root, stamp + 3600))
        if state["hours"][-1]["invalid"]:
            raise ValueError("对应仓位无法按整点盘口估值")
    sequence = [sum(h["pnl"].values()) for h in state["hours"]]
    result = rate_summary(sequence, original["capital"])
    result.update(
        first=utc(first),
        end=utc(end),
        hourly=sequence,
        trades=len(state["trades"]),
        fees=sum(p["fees"] for p in state["positions"].values()),
        funding=sum(p["funding"] for p in state["positions"].values()),
    )
    return result


def compare(root, name):
    summary = recompute(root, name)
    folder = root / name
    source = json.loads((folder / "paper.json").read_text())
    model = json.loads((folder / "model.json").read_text())
    if not source.get("rate"):
        raise ValueError("对照需要组合模拟账户")
    if summary["completed"] != len(source["hours"]):
        raise ValueError("核对期间账本发生更新")
    base = replay(root, name, source, model, False)
    retained = replay(root, name, source, model, True)
    observed = retained if model.get("reinvest") else base
    for i, amount in enumerate(summary["hourly_net"]):
        check(observed["hourly"][i], amount, "原账户回放收益")
    return dict(
        fixed=base,
        reinvest=retained,
        model=summary["model"],
        verified=summary["checked_books"],
        difference=retained["usdt_per_hour"] - base["usdt_per_hour"],
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--groups", nargs="+", required=True)
    args = cli.parse_args()
    out = {}
    for group in args.groups:
        if group not in {p.parent.name for p in args.state.glob("*/paper.json")}:
            cli.error("账户不存在")
        row = compare(args.state, group)
        out[group] = row
        print(
            group,
            row["fixed"]["hours"],
            row["fixed"]["usdt_per_hour"],
            row["reinvest"]["usdt_per_hour"],
            row["verified"],
            flush=True,
        )
    atomic_json(args.output, out)


if __name__ == "__main__":
    main()
