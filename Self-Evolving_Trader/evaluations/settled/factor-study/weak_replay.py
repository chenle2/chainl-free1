from __future__ import annotations
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from sim.attribution import midpoint, account
from sim.book_receipt import save
from sim.paper import new_account, book_fill
from sim.basket import utc
from sim.regime_observation import digest
from sim.group_ledger import advance, frozen, read
from sim.live_table import write
from weak_observation import TIME, SCHEMES, observe, GESTURE, VERSION, ADVICE, BOOK
from capital_control import collect, TRIAL, check

SEAL = "3ab043c97bc0b56d1107df2c3e08157a5352329ce1536ddfe8f1adfd1a3b3699"
PORTIONS = ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.25, 0.25), (1.0, 0.0))


def change(state, plan, names, arm, folder, market):
    details = []
    settings = state["scenario"]["costs"]
    for s, fraction in zip(names, PORTIONS[arm], strict=True):
        if fraction == 0.0:
            continue
        before = state["positions"][s]
        qty = before["qty"]
        assert qty > 0.0
        order = market["entries"][s]
        depth = order["book"]
        raw = order["rules"]
        moved = round(math.floor(qty * fraction / raw["step"] + 1.0e-8) * raw["step"], 12)
        if moved < raw["minimum"] - 1.0e-9:
            continue
        target = round(qty - moved, 12)
        if target < raw["minimum"]:
            target = 0.0
        assert 0.0 <= target < qty
        mid = midpoint(depth)
        value = (qty - target) * mid
        participation = value / max(1.0, plan["volume"][s] * 0.001)
        cost = dict(settings, slippage=settings["slippage"] * (1 + math.sqrt(participation)))
        trade = book_fill(before, s, target, target * mid / state["capital"], depth, cost, order["time"])
        assert trade and abs(trade["quantity"] + qty - target) < 1.0e-6
        trade["book_sha256"] = save(folder, TIME, s, order["time"], depth, raw)
        state["trades"].append(trade)
        details.append(
            [
                arm,
                s,
                order["time"],
                qty,
                target,
                mid,
                trade["price"],
                value,
                trade["fee"],
                trade["quantity"] * (trade["price"] - mid),
                trade["book_sha256"],
            ]
        )
    return details


def one(arm, uid, setup, events, meta, t):
    path = BOOK / uid
    state = new_account(read(path / "model.json"), meta["versions"][uid], meta["start"])
    check_basis = read(path / "paper.json")
    hours = (t - TIME) // 3600
    marks = []
    trades = []
    hourly = []
    with TemporaryDirectory() as tmp:
        source = Path(tmp)
        for ts, (market, signal, charge, terminal) in events.items():
            advance(state, source, uid, signal, market, charge, terminal)
            if ts < TIME:
                continue
            if ts == TIME:
                plan = state["forecasts"][-1]["allocation"]
                if plan["due"]:
                    raise ValueError("原账户同时调整，须单列执行口径")
                assert all(
                    abs(state["positions"][s]["qty"] - setup["units"][s]) < 1.0e-7 for s in setup["assets"]
                )
                trades = change(state, plan, setup["assets"], arm, source, market)
            nav = math.fsum(state["mark"]["nav"].values())
            marks.append(nav)
            if not terminal:
                values = [
                    p["qty"] * midpoint(market["entries"][s]["book"]) for s, p in state["positions"].items()
                ]
                hourly.append([arm, utc(ts), nav, math.fsum(values), math.fsum(abs(v) for v in values)])
            else:
                hourly.append([arm, utc(ts), nav, None, None])
        assert len(marks) == hours + 1 and not any(z["invalid"] for z in state["hours"])
        if arm == 0:
            part = dict(check_basis, hours=[r for r in check_basis["hours"] if r["end"] <= t])
            check(state, part, t + (0 if hours else 3600))
        if hours:
            _, ledger = account(source, state, TIME, t, events[TIME][0]["before"], events[t][0]["before"])
            assert not ledger.missing and abs(ledger.net - (marks[-1] - marks[0])) < 1.0e-6
            parts = [
                ledger.price_pnl + ledger.spread,
                ledger.spread,
                ledger.fee,
                ledger.funding,
                ledger.reserve,
            ]
        else:
            parts = [0.0] * 5
    high = state["capital"] + marks[0]
    draw = 0.0
    for gain in marks:
        v = state["capital"] + gain
        high = max(v, high)
        draw = max(draw, 100 * (1.0 - v / high))
    profit = marks[-1] - marks[0]
    assert abs(profit - parts[0] + math.fsum(parts[1:])) < 1.0e-6
    return (
        [arm, SCHEMES[arm], hours, marks[0], math.fsum(q[7] for q in trades), profit, draw, *parts],
        trades,
        hourly,
    )


def report(t):
    document, uid, names, events, receipts = observe()
    signal = read(GESTURE)
    assert digest(GESTURE) == SEAL and signal["proof"] == receipts and signal["checks"] == events
    assert VERSION == signal["plan"] and signal["eligible"] and signal["issued_ms"] < TIME * 1000
    assert t in [TIME, *document["stops"]]
    meta, record, proof = collect(t)
    if t == TIME:
        path = BOOK / "events" / str(t)
        record[t] = (record[t][0], read(path / "decision.json"), read(path / "funding.json"), False)
        for name in ("decision.json", "funding.json"):
            proof[str(t)][name] = digest(path / name)
    witness = BOOK / "witness" / f"{TIME}.json"
    assert read(witness)["received"] < 1000 * TIME
    rows = []
    orders = []
    data = []
    for k in range(len(PORTIONS)):
        values, activity, holdings = one(k, uid, signal, record, meta, t)
        rows.append(values)
        orders.extend(activity)
        data.extend(holdings)
    reference = rows[0][5]
    for r in rows:
        r.extend([r[5] - reference, r[6] - rows[0][6]])
    moves = [midpoint(record[t][0]["before"][s]) / midpoint(record[TIME][0]["before"][s]) - 1 for s in names]
    out = ADVICE / "weak-long" / str(t)
    out.mkdir(exist_ok=True, parents=True)
    files = {}
    for file, labels, table in [
        (
            "effects",
            "编号 动作 小时 调整前累计净收益 实际减仓额 调整后净收益 调整后最大回撤 中间价损益 价差和滑点 手续费 资金费 退出成本变化 相对不动 回撤变化",
            rows,
        ),
        (
            "orders",
            "编号 合约 成交时刻 原数量 新数量 中间价 成交价 名义额 手续费 价差和滑点 盘口摘要",
            orders,
        ),
        ("marks", "编号 时间 累计收益 成交后净敞口 成交后总持仓", data),
    ]:
        destination = out / (file + ".csv")
        assert all(len(r) == len(labels.split()) for r in table)
        write(
            destination,
            labels.split(),
            [[(round(v, 8) or 0.0) if isinstance(v, float) else v for v in r] for r in table],
        )
        files[destination.name] = digest(destination)
    preferred = rows[1][5]
    frozen(
        out / "check.json",
        dict(
            plan=VERSION,
            registration=SEAL,
            through=t,
            initial=TIME,
            trial=TRIAL,
            witness=digest(witness),
            program=digest(Path(__file__)),
            files=files,
            proofs=proof,
            moves=moves,
            relative=moves[0] - moves[1],
            primary=t == document["stops"][1],
            direction=(moves[0] < moves[1]) if t > TIME else None,
            better=all(preferred > rows[i][5] + 1.0e-8 for i in (0, 2, 3)) if t > TIME else None,
        ),
    )
    print(utc(t), len(orders), [(r[0], round(r[4], 2), round(r[5], 5), round(r[-2], 5)) for r in rows])
    print("相对涨幅", moves[0] - moves[1])


if __name__ == "__main__":
    report(int(sys.argv[1]))
