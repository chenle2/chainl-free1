from __future__ import annotations
from collections import defaultdict, Counter
from pathlib import Path
import csv, time, sys, math, json
from sim.trader_plans import plan_for, ledger
from sim.trader_view import checksum
from sim.regime_observation import digest, current
from sim.group_ledger import read, frozen, verify
from sim.paper import new_account
from sim.trader_cards import make_card, revision, publish_cards
from sim.action_effect import separate
from sim.loss_attribution import cycle
from sim.loss_diagnostics import verdict
from sim.attribution import midpoint
from sim.live_table import write
from sim.basket import utc
from sim.cards import load_cards
from iteration_study import LOC
from live_inputs import HOME as SOURCE
from audit_forward import ROOT as BOOK, identity, receipt

FOLDER = BOOK.parent / "forward-desk"
CARDS = Path("knowledge/cards/forward")
PRIOR = Path("knowledge/cards/portfolio")
HUMAN = Path("knowledge/cards/market_reviews")


def cases(spec, clock):
    pools = defaultdict(list)
    records = {}
    for store in [PRIOR, CARDS]:
        if not (store / "index.json").exists():
            continue
        records[store.name] = digest(store / "index.json")
        grouped = ledger(store)
        for values in grouped.values():
            for card in values:
                pools[card["meta"]["model"]].append(card)
    records["review"] = digest(HUMAN / "index.json")
    return {"forward." + s: pools[version] for s, version in spec["versions"].items()}, records


def names(view, when, start):
    from sim.trader_view import label

    items = load_cards(label(view), directory=HUMAN)
    return [
        c["card_id"]
        for c in items
        if c.get("meta", {}).get("available_ms", start + 1) < start and c["meta"]["end_time"] <= when - 3600
    ]


def make(t):
    trial = identity(BOOK)
    before, input_record, order = receipt(BOOK, trial, t)
    file = FOLDER / "plans" / f"{t}.json"
    if file.exists():
        assert read(file)["issued_ms"] < t * 1000
        print("已留存", t, digest(file))
        return
    start = time.time_ns() // 1000000
    assert order["issued_ms"] <= before["received"] <= start < t * 1000
    view = current(LOC, t, trial["symbols"], SOURCE / str(t), 504)
    assert view["supplementary"] == before["market"]
    period = dict(boundary=t, universes={"liquid": view})
    registry, index = cases(trial, start)
    cards = names(view, t, start)
    target = {}
    for name, version in trial["versions"].items():
        folder = BOOK / name
        model = read(folder / "model.json")
        state = read(folder / "paper.json") if t > trial["start"] else new_account(model, version, t)
        assert state["next"] == t and not state["invalid"]
        uid = "forward." + name
        plan = plan_for(uid, folder, state, model, period, registry, start, True, 6)
        assert plan["scene"]["issued"] * 1000 <= start
        target[uid] = plan
    stamp = time.time_ns() // 1000000
    assert len(target) == 18 and start <= stamp < t * 1000
    frozen(
        file,
        dict(
            boundary=t,
            started_ms=start,
            issued_ms=stamp,
            mode="事前记录",
            source=before["decision"],
            market=view,
            archive=index,
            context_cards=cards,
            plans=target,
        ),
    )
    print(
        utc(t),
        len(target),
        len(cards),
        sum(len(v["prior"]) for v in target.values()),
        Counter(v["choice"] for v in target.values()),
        (t * 1000 - stamp) / 1000,
        digest(file),
        flush=True,
    )


def market_tape(root, trial, t):
    acct = trial["symbols"]
    paths = {s: {} for s in acct}
    periods = {}
    for now in range(trial["start"], t + 1, 3600):
        directory = root / "events" / str(now)
        for s, book in read(directory / "before.json").items():
            paths[s][str(now)] = midpoint(book)
        if now < t:
            periods[str(now)] = read(directory / "funding.json")["rows"]
    assert all(len(v) == (t - trial["start"]) // 3600 + 1 for v in paths.values())
    return paths, periods


def evaluate(book, trial, t, proposals, past):
    prices, rates = market_tape(book, trial, t)
    rows = []
    breakdown = []
    records = []
    for name, version in trial["versions"].items():
        uid = "forward." + name
        path = book / name
        state = read(path / "paper.json")
        profile = read(path / "model.json")
        intervals = cycle(path, None)
        assert len(intervals) == (t - trial["start"]) // 3600
        for event in intervals:
            begin = event["signal_at"]
            horizon = event.get("horizon")
            if horizon and begin + horizon * 3600 <= t:
                end = begin + horizon * 3600
                carry = defaultdict(float)
                for step in range(begin + 3600, end, 3600):
                    for symbol, stamp, pct, mark in rates[str(step)]:
                        carry[symbol] += pct * mark
                value = math.fsum(
                    (prices[s][str(end)] - prices[s][str(begin)] - carry[s]) / prices[s][str(begin)]
                    for s in prices
                ) / len(prices)
                event["target_move"] = value
                event["direction_grade"] = "一致" if (value > 0) == (event["score"] > 0) else "相反"
        for event in intervals:
            at = event["start"]
            plan = proposals[at]
            n = plan["plans"][uid]
            assert n["scene"]["model"] == version and n["scene"]["cutoff"] == at - 3600
            card = make_card(uid, path, book, book.parent, state, profile, intervals, event, plan, t, rates)
            parts = separate(card)
            records.append(parts)
            options = parts["counterfactual"]["options"]
            selected = parts["decision"]["choice"]
            detail = options.get(selected)
            longer = parts["counterfactual"]["six_hours"]
            six = longer.get(selected, {}).get("delta") if longer else None
            test = detail.get("delta") if detail else None
            row = [
                name,
                utc(at),
                event["net"],
                event["action"],
                event["driver_text"],
                event["worst"],
                event["worst_net"],
                event["direction_grade"],
                verdict(event),
                n["rule"],
                n["revision"],
                len(n["prior"]),
                test,
                six,
                parts["status"],
            ]
            rows.append(row)
            assert abs(math.fsum(v for v in event["parts"].values() if v is not None) - event["net"]) < 1.0e-6
            breakdown.extend([name, utc(at), label, v] for label, v in event["parts"].items())
    return rows, breakdown, records


def review(t):
    trial = identity(BOOK)
    status = verify(BOOK)
    assert status["through"] == t and trial["start"] < t <= trial["end"]
    plans = {}
    for moment in range(trial["start"], t, 3600):
        file = FOLDER / "plans" / f"{moment}.json"
        ticket = read(file)
        witness = read(FOLDER / "received" / f"{moment}.json")
        assert witness["sha256"] == digest(file) and ticket["boundary"] == moment
        assert ticket["issued_ms"] <= witness["stamp"] < moment * 1000 and ticket["source"] == digest(
            BOOK / "events" / str(moment) / "decision.json"
        )
        plans[moment] = ticket
    old = {c["card_id"]: c for block in ledger(CARDS).values() for c in block}
    rows, breakdown, scores = evaluate(BOOK, trial, t, plans, old)
    folder = FOLDER / "results" / str(t)
    folder.mkdir(parents=True, exist_ok=True)
    write(
        folder / "decisions.csv",
        "账户 时点UTC 净收益 账户动作 主要损益来源 最差合约 最差合约损益 方向验证 原因假设 事前建议 修订 引用经验数 首小时净变化 六小时净变化 复核结论".split(),
        rows,
    )
    write(folder / "contributions.csv", ["账户", "时点UTC", "分项", "损益"], breakdown)
    if not (folder / "issuance.json").exists():
        frozen(
            folder / "issuance.json",
            dict(
                at=time.time_ns() // 1000000,
                boundary=t,
                sources={str(m): checksum(q) for m, q in plans.items()},
            ),
        )
    stamp = read(folder / "issuance.json")
    assert stamp["boundary"] == t and stamp["sources"] == {str(m): checksum(q) for m, q in plans.items()}
    revised = [revision(c, old.get(c["card_id"]), stamp["at"]) for c in scores]
    assert len(old) <= len(revised) == status["hours"] * 18 and set(old) <= set(c["card_id"] for c in revised)
    index = publish_cards(CARDS, revised, t, stamp["at"])
    frozen(
        folder / "index.json",
        dict(
            through=t,
            book=digest(BOOK / "status.json"),
            cases=len(rows),
            losses=sum(r[2] < -1.0e-8 for r in rows),
            cards=index,
            files={
                name: digest(folder / name)
                for name in ["decisions.csv", "contributions.csv", "issuance.json"]
            },
        ),
    )
    print(
        utc(t),
        len(rows),
        sum(r[2] < -1.0e-8 for r in rows),
        sum(c["meta"]["version"] > 1 for c in revised),
        digest(folder / "index.json"),
    )


if __name__ == "__main__":
    operation = sys.argv[1]
    assert operation in ("make", "review")
    (make if operation == "make" else review)(int(sys.argv[2]))
