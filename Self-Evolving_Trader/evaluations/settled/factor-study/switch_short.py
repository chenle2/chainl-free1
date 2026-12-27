from __future__ import annotations
from pathlib import Path
import math
import sys
from tempfile import TemporaryDirectory
from capital_control import BOOK, TRIAL, collect, check
from sequential_book import QUOTE, KEY, TIMING, OUTPUT
from short_plan import PLAN, SIGNATURE, FILE, TIME
from sim.book_receipt import save, validate
from sim.paper import book_fill, new_account
from sim.basket import utc
from sim.group_ledger import advance, read, frozen
from sim.live_table import write
from sim.regime_observation import digest
from sim.attribution import account, midpoint

ACTIONS = ("原方案", "AKE减半", "退出AKE", "等额换成SOL")


def active_inputs():
    assert digest(PLAN) == SIGNATURE and digest(FILE) == KEY
    config, earlier = read(PLAN), read(FILE)
    assert config["issued_ms"] <= earlier["registered"] < TIME * 1000
    assert all(digest(Path(k)) == v for k, v in earlier["evidence"].items())
    sample = read(QUOTE)
    assert sample["plan"] == KEY and sample["protocol"] == TIMING and sample["when"] == TIME
    assert sample["engine"] == digest(Path(__file__).with_name("sequential_book.py"))
    raw = BOOK / f"events/{TIME}/market.json"
    if sample["book"]:
        assert sample["source"] == digest(raw)
        b = sample["book"]
        validate(b, TIME, config["other"], b["time"])
        original = read(raw)["entries"][config["source"]]
        assert original["time"] <= b["ordered"] <= b["time"] < (TIME + 70) * 1000
        assert original["time"] <= b["book"]["E"] and b["ordered"] >= (TIME + 20) * 1000
    return config, earlier, sample["book"]


def trade(state, rule, label, symbol, target, receipt, directory):
    pos = state["positions"][symbol]
    terms = state["scenario"]["costs"]
    price = midpoint(receipt["book"])
    cash = abs(target - pos["qty"]) * price
    ratio = cash / max(1.0, rule["volume"][symbol] * 0.001)
    costs = dict(terms, slippage=terms["slippage"] * (1 + math.sqrt(ratio)))
    deal = book_fill(
        pos, symbol, target, target * price / state["capital"], receipt["book"], costs, receipt["time"]
    )
    assert deal is not None
    deal["book_sha256"] = save(directory, TIME, symbol, receipt["time"], receipt["book"], receipt["rules"])
    state["trades"].append(deal)
    actual = abs(deal["quantity"]) * deal["price"]
    return [
        label,
        symbol,
        receipt["time"],
        deal["quantity"],
        price,
        deal["price"],
        cash,
        actual,
        deal["fee"],
        deal["quantity"] * (deal["price"] - price),
        deal["book_sha256"],
    ]


def revise(state, scenario, config, lock, market, later, directory):
    rule = state["forecasts"][-1]["allocation"]
    if rule["due"]:
        return [], "该时点需调仓"
    primary = config["source"]
    other = config["other"]
    old = state["positions"][primary]["qty"]
    assert old == lock["units"] < 0.0
    if state["positions"][other]["qty"]:
        return [], "已有替代合约持仓"
    if not scenario:
        return [], "保留"
    close = market["entries"][primary]
    lot = close["rules"]
    closed = abs(old)
    if scenario == 1:
        closed = math.floor(closed * 0.5 / lot["step"] + 1.0e-9) * lot["step"]
    if closed < lot["minimum"]:
        return [], "可减数量不足"
    remaining = round(old + closed, 12)
    if abs(remaining) < lot["minimum"]:
        remaining = 0.0
    sale = trade(state, rule, scenario, primary, remaining, close, directory)
    if scenario != 3:
        return [sale], "已按方案减仓"
    if later is None:
        return [sale], "已平仓，缺少后续报价"
    if not all(e["time"] <= later["ordered"] for e in market["entries"].values()):
        return [sale], "已平仓，参照报价晚于第二笔请求"
    price = midpoint(later["book"])
    exposure = math.fsum(
        abs(p["qty"]) * midpoint(market["entries"][s]["book"]) for s, p in state["positions"].items()
    )
    equity = state["capital"] + math.fsum(state["mark"]["nav"].values())
    budget = min(equity, state["capital"]) * 0.98
    allowed = min(
        sale[6], sale[7], 0.25 * budget, 0.0025 * rule["volume"][other], max(0.0, budget - exposure)
    )
    lot = later["rules"]
    qty = round(math.floor(allowed / price / lot["step"] + 1.0e-9) * lot["step"], 12)
    if qty < lot["minimum"] or qty * price < lot["notional"]:
        return [sale], "已平仓，新仓数量不足"
    purchase = trade(state, rule, scenario, other, -qty, later, directory)
    assert purchase[6] <= allowed + 1.0e-6 and purchase[7] <= allowed + 1.0e-6
    assert purchase[2] > sale[2]
    return [sale, purchase], "已换仓"


def assess(stop, scenario, meta, events, config, proof, later):
    uid = config["uid"]
    status = read(BOOK / uid / "paper.json")
    model = read(BOOK / uid / "model.json")
    assert not model["reinvest"]
    state = new_account(model, meta["versions"][uid], meta["start"])
    values = []
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        for t, (market, order, charge, terminal) in events.items():
            advance(state, directory, uid, order, market, charge, terminal)
            if t == TIME:
                records, message = revise(state, scenario, config, proof, market, later, directory)
            if t >= TIME:
                values.append(math.fsum(state["mark"]["nav"].values()))
        if scenario == 0:
            actual = dict(status, hours=[h for h in status["hours"] if h["end"] <= stop])
            check(state, actual, stop if stop > TIME else stop + 3600)
        if stop == TIME:
            components = [0.0] * 5
        else:
            _, r = account(directory, state, TIME, stop, events[TIME][0]["before"], events[stop][0]["before"])
            assert not r.missing and abs(r.net - values[-1] + values[0]) < 1.0e-6
            components = [r.price_pnl + r.spread, r.spread, r.fee, r.funding, r.reserve]
    risk = 0.0
    asset = state["capital"] + values[0]
    for pnl in values:
        wealth = state["capital"] + pnl
        asset = max(asset, wealth)
        risk = max(risk, 100 * (1 - wealth / asset))
    assert len(values) == 1 + (stop - TIME) // 3600
    return [
        scenario,
        ACTIONS[scenario],
        message,
        len(values) - 1,
        values[0],
        values[-1] - values[0],
        risk,
        *components,
    ], records


def main(stop):
    config, receipt, later = active_inputs()
    assert stop in (TIME, TIME + 3600, TIME + 10800)
    meta, events, stamps = collect(stop)
    if stop == TIME:
        parent = BOOK / "events" / str(TIME)
        for f in ("decision.json", "funding.json"):
            stamps[str(TIME)][f] = digest(parent / f)
        events[stop] = (events[stop][0], read(parent / "decision.json"), read(parent / "funding.json"), False)
    rows = []
    deals = []
    for i in range(4):
        details, orders = assess(stop, i, meta, events, config, receipt, later)
        rows.append(details)
        deals.extend(orders)
    for record in rows:
        record.extend([record[5] - rows[0][5], record[5] - rows[2][5], record[6] - rows[0][6]])
    path = OUTPUT / str(stop)
    path.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, names, table in [
        (
            "choices",
            "编号 方案 情况 小时 调整前收益 后续净收益 回撤 中间价损益 价差滑点 手续费 资金费 退出成本变化 相对原持仓 相对退出 回撤变化",
            rows,
        ),
        ("orders", "编号 合约 成交时间 数量 中间价 模拟价格 名义持仓 成交额 手续费 价差滑点 盘口摘要", deals),
    ]:
        dest = path / (name + ".csv")
        assert all(len(r) == len(names.split()) for r in table)
        write(
            dest,
            names.split(),
            [[(round(v, 9) or 0.0) if isinstance(v, float) else v for v in r] for r in table],
        )
        results[dest.name] = digest(dest)
    moves = {
        s: midpoint(events[stop][0]["before"][s]) / midpoint(events[TIME][0]["before"][s]) - 1
        for s in receipt["cases"]
    }
    if stop > TIME and rows[3][2] == "已换仓":
        directional = moves[config["source"]] > moves[config["other"]]
        useful = rows[3][-3] > 1.0e-7 and rows[3][-2] > 1.0e-7 and rows[3][-1] <= 1.0e-9
    else:
        directional = useful = None
    frozen(
        path / "verified.json",
        dict(
            source=TRIAL,
            seal=KEY,
            quote=digest(QUOTE),
            through=stop,
            market=stamps,
            code=digest(Path(__file__)),
            main=stop == TIME + 10800,
            direction=directional,
            accepted=useful,
            moves=moves,
            files=results,
        ),
    )
    print(utc(stop), [(r[1], r[2], round(r[5], 4), round(r[-3], 4), round(r[-1], 5)) for r in rows])
    print(moves, [(r[0], r[1], r[2], round(r[6], 4)) for r in deals])


if __name__ == "__main__":
    main(int(sys.argv[1]))
