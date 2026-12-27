from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import math
from sim.paper import book_fill, new_account
from sim.attribution import account, midpoint
from sim.book_receipt import save, validate
from sim.basket import utc
from sim.group_ledger import advance, read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from capital_control import collect, check, BOOK
from flow_reversal import data, signal, FILE, ROOT, TERMS, EVENT

KEY = "37cc1ccd86a8d07860e6a7a263269b9011a67e709fc0f78b0d61d7a200c15372"


def verified_plan():
    assert digest(FILE) == KEY
    registered = read(FILE)
    assert registered["rules"] == TERMS and signal(registered["fields"]) == registered["market"]
    fields, proof = data(EVENT)
    assert fields == registered["fields"] and proof == registered["proof"]
    assert proof["stamp"] < registered["registered"] < EVENT * 1000
    assert all(digest(Path(k)) == v for k, v in registered["sources"].items())
    return registered


def target(plan, held, orders, arm):
    gross = {s: abs(q) * midpoint(orders[s]["book"]) for s, q in held.items()}
    total = math.fsum(gross.values())
    quantity = math.fsum(gross[s] for s in plan)
    goal = quantity * (0.0, 0.5, 0.5, 1.0)[arm]
    chosen = held.keys() if arm == 2 else plan
    fraction = goal / (total if arm == 2 else quantity) if goal else 0.0
    moves = {}
    for s in chosen:
        rules = orders[s]["rules"]
        q = held[s]
        units = round(math.floor(abs(q) * fraction / rules["step"] + 1.0e-8) * rules["step"], 12)
        if units + 1.0e-10 < rules["minimum"] or not units:
            continue
        keep = round(max(0.0, abs(q) - units), 12)
        if keep < rules["minimum"]:
            keep = 0.0
        assert 0 <= keep < abs(q)
        moves[s] = -keep
    return moves, goal


def act(state, store, uid, initial, arm, event, allocation):
    orders = event["entries"]
    shorts = initial["negative"]
    if allocation["due"]:
        return "原策略调仓", 0.0, 0.0, []
    observed = {s: z["qty"] for s, z in state["positions"].items() if z["qty"] < 0}
    assert shorts == observed
    if not initial["selected"]:
        return "无符合条件的空头", 0.0, 0.0, []
    if arm == 0:
        return "维持原数量", 0.0, 0.0, []
    changes, goal = target(initial["selected"], shorts, orders, arm)
    records = []
    for s, new in changes.items():
        action = orders[s]
        book = action["book"]
        at = action["time"]
        validate(action, EVENT, s, at)
        assert EVENT * 1000 <= book["E"] and at < (EVENT + 120) * 1000
        q = shorts[s]
        mid = midpoint(book)
        amount = (new - q) * mid
        share = amount / max(1.0, allocation["volume"][s] * 0.001)
        raw = state["scenario"]["costs"]
        costs = dict(raw, slippage=raw["slippage"] * (1.0 + math.sqrt(share)))
        trade = book_fill(state["positions"][s], s, new, new * mid / state["capital"], book, costs, at)
        assert trade and trade["quantity"] > 0 and abs(q + trade["quantity"] - new) < 1.0e-7
        mark = save(store, EVENT, s, at, book, action["rules"])
        trade["book_sha256"] = mark
        state["trades"].append(trade)
        records.append(
            [
                uid,
                arm,
                s,
                at,
                q,
                new,
                mid,
                trade["price"],
                amount,
                trade["fee"],
                (new - q) * (trade["price"] - mid),
                mark,
            ]
        )
    total = math.fsum(v[8] for v in records)
    return "已减仓" if records else "低于最小量", goal, total, records


def observe(stop):
    ticket = verified_plan()
    assert stop in (EVENT, *[EVENT + h * 3600 for h in TERMS["intervals"]])
    meta, events, proof = collect(stop)
    if stop == EVENT:
        files = BOOK / f"events/{EVENT}"
        extra = ["market.json", "decision.json", "funding.json"]
        events[EVENT] = (*[read(files / name) for name in extra], False)
        proof[str(EVENT)] = {name: digest(files / name) for name in extra}
    assert ticket["registered"] < events[EVENT][1]["issued_ms"] < EVENT * 1000
    return ticket, meta, events, proof


def study(uid, arm, end, setup):
    ticket, meta, events, _ = setup
    folder = BOOK / uid
    model = read(folder / "model.json")
    state = new_account(model, meta["versions"][uid], meta["start"])
    track = []
    with TemporaryDirectory() as tmp:
        store = Path(tmp)
        for t, (market, decision, charge, terminal) in events.items():
            advance(state, store, uid, decision, market, charge, terminal)
            if t < EVENT:
                continue
            scheduled = not terminal and state["forecasts"][-1]["allocation"]["due"]
            if t == EVENT:
                status, asked, size, orders = act(
                    state,
                    store,
                    uid,
                    ticket["before"][uid],
                    arm,
                    market,
                    state["forecasts"][-1]["allocation"],
                )
            nav = math.fsum(state["mark"]["nav"].values())
            track.append([uid, arm, utc(t), nav, int(scheduled)])
        assert len(track) == (end - EVENT) // 3600 + 1 and not any(h["invalid"] for h in state["hours"])
        if arm == 0:
            check(state, read(folder / "paper.json"), end if end > EVENT else EVENT + 3600)
        net = track[-1][3] - track[0][3]
        if end > EVENT:
            _, total = account(store, state, EVENT, end, events[EVENT][0]["before"], events[end][0]["before"])
            assert total.missing == 0 and abs(total.net - net) < 1e-6
            parts = [
                total.price_pnl + total.spread,
                -total.spread,
                -total.fee,
                -total.funding,
                -total.reserve,
            ]
        else:
            parts = [0.0] * 5
        assert abs(math.fsum(parts) - net) < 1.0e-6
    peak = risk = 0.0
    for mark in track:
        value = state["capital"] + mark[3]
        peak = max(peak, value)
        risk = max(risk, 100 * (1.0 - value / peak))
    return (
        [uid, arm, TERMS["grid"][arm], status, (end - EVENT) // 3600, asked, size, net, risk, *parts],
        orders,
        track,
    )


def main(end):
    ready = observe(end)
    ticket, _, events, proof = ready
    folder = ROOT / str(end)
    folder.mkdir(exist_ok=True)
    rows = []
    fills = []
    tracks = []
    stats = []
    failures = []
    for uid, initial in ticket["before"].items():
        result = {}
        for arm in range(4):
            try:
                row, orders, hours = study(uid, arm, end, ready)
            except ValueError as err:
                if arm == 0 or "深度不足" not in str(err):
                    raise
                failures.append([uid, arm, str(err)])
                continue
            result[arm] = row
            rows.append(row)
            fills.extend(orders)
            tracks.extend(hours)
        if len(result) < 4:
            continue
        keep, half, distributed, exit_all = map(result.get, range(4))
        if half[3] != "已减仓":
            continue
        delta = half[7] - keep[7]
        contrast = half[7] - distributed[7]
        risk = half[8] - keep[8]
        difference = abs(half[6] - distributed[6]) / half[6]
        distance = abs(half[5] - distributed[6]) / half[5]
        fair = distance <= 0.01
        outcome = (
            bool(fair and delta > 1e-7 and contrast > 1.0e-7 and risk <= 1.0e-8) if end > EVENT else None
        )
        stats.append(
            [
                uid,
                ",".join(initial["selected"]),
                half[6],
                distributed[6],
                difference * 100,
                distance * 100,
                int(fair),
                delta,
                contrast,
                risk,
                exit_all[7] - keep[7],
                int(outcome) if outcome is not None else None,
            ]
        )
    actual = next((v for v in stats if v[0] == TERMS["lead"]), None)
    assert len(rows) + len(failures) == 72
    names = {}
    files = [
        (
            "values",
            "账户 编号 处置 观察状态 自然小时 目标减仓额 实际减仓额 净收益 最大回撤 中间价损益 交易价差滑点影响 手续费影响 资金费影响 平仓准备影响",
            rows,
        ),
        (
            "actions",
            "账户 编号 合约 时间戳 原数量 新数量 中间价 成交价 减仓额 手续费 价差滑点 盘口摘要",
            fills,
        ),
        ("path", "账户 编号 截至UTC 累计净收益 原策略计划调仓", tracks),
        (
            "paired",
            "账户 选中合约 指定减仓额 分散减仓额 相差百分比 分散偏离目标百分比 可比 对持有增量 对分散增量 对持有回撤变化 指定全平对持有增量 同时通过",
            stats,
        ),
        ("missing", "账户 编号 原因", failures),
    ]
    for name, labels, items in files:
        path = folder / (name + ".csv")
        assert all(len(v) == len(labels.split()) for v in items)
        write(path, labels.split(), items)
        names[path.name] = digest(path)
    changes = {}
    if end > EVENT:
        for item in ticket["market"]["selected"]:
            first = midpoint(events[EVENT][0]["before"][item])
            last = midpoint(events[end][0]["before"][item])
            changes[item] = last / first - 1
        opening = ROOT / str(EVENT) / "confirmation.json"
        assert digest(folder / "actions.csv") == read(opening)["files"]["actions.csv"]
        if end == EVENT + 21600:
            previous = ROOT / str(EVENT + 3600) / "actions.csv"
            assert digest(previous) == digest(folder / "actions.csv")
    receipt = dict(
        plan=KEY,
        code=digest(Path(__file__)),
        initial=EVENT,
        through=end,
        events=proof,
        files=names,
        matched=len(stats),
        missing=len(failures),
        passed=sum((v[-1] or 0) for v in stats),
        lead=actual,
        changes=changes,
    )
    frozen(folder / "confirmation.json", receipt)
    print("已复核", end, len(rows), len(fills), len(failures), len(stats), receipt["passed"], flush=True)
    print("主要比较", actual)
    print(
        "对照",
        [
            (row[2], round(row[7], 4), round(row[8], 4), round(row[6], 2))
            for row in rows
            if row[0] == TERMS["lead"]
        ],
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
