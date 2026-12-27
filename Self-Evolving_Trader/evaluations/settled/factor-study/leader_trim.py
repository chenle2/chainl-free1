import sys
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from sim.attribution import midpoint
from sim.basket import utc
from sim.live_table import write
from sim.group_ledger import advance, frozen, read, verify
from sim.regime_observation import digest
from sim.paper import new_account, book_fill
from capital_control import BOOK, TRIAL, check

ROOT = BOOK.parent / "forward-desk"
PLAN = ROOT / "theses/trim-1798340400.json"
TAG = "75d056a68721282ddbb43b91346299fa9f18c91d7c80fc765d92d7ca67133df7"


def trim(state, portfolio, symbol, mode, tape, volumes):
    value = {s: midpoint(x["book"]) for s, x in tape.items()}
    units = {s: abs(q["qty"]) * value[s] for s, q in state["positions"].items()}
    assert state["positions"][symbol]["qty"] < 0
    gross = math.fsum(units.values())
    desired = (0.0, 0.5, 1.0, 0.5)[mode] * units[symbol]
    output = []
    amount = 0.0
    for s, position in state["positions"].items():
        qty = position["qty"]
        share = desired / gross if mode == 3 else desired / units[symbol] if s == symbol else 0.0
        if not qty or not share:
            continue
        b = tape[s]
        lots = b["rules"]
        moved = round(math.floor(share * abs(qty) / lots["step"] + 1.0e-8) * lots["step"], 12)
        if moved + 1.0e-10 < lots["minimum"]:
            continue
        remaining = round(max(0.0, abs(qty) - moved), 12)
        if remaining < lots["minimum"]:
            remaining = 0.0
        target = math.copysign(remaining, qty)
        turnover = abs(qty - target) * value[s]
        if not turnover:
            continue
        assert abs(target) <= abs(qty) and target * qty >= 0
        impact = turnover / max(1.0, volumes[s] * 0.001)
        settings = state["scenario"]["costs"]
        costs = dict(settings, slippage=settings["slippage"] * (1.0 + math.sqrt(impact)))
        order = book_fill(
            position, s, target, target * value[s] / state["capital"], b["book"], costs, b["time"]
        )
        assert order and math.isclose(order["quantity"], target - qty, abs_tol=1.0e-10)
        q = order["quantity"]
        state["trades"].append(order)
        output.append(
            [
                portfolio,
                mode,
                s,
                b["time"],
                qty,
                target,
                q,
                value[s],
                order["price"],
                order["fee"],
                q * (order["price"] - value[s]),
                turnover,
            ]
        )
        amount += turnover
    return desired, amount, output


def evidence(stop):
    assert digest(PLAN) == TAG and digest(BOOK / "trial.json") == TRIAL
    intent = read(PLAN)
    assert intent["trial"] == TRIAL and intent["issued"] < intent["time"] * 1000
    for ts, files in intent["sources"].items():
        assert all(digest(BOOK.parent / "indicative" / ts / f) == code for f, code in files.items())
    assert stop in (intent["time"], *intent["review"]) and verify(BOOK)["through"] >= stop
    trial = read(BOOK / "trial.json")
    events = []
    proofs = {}
    for t in range(trial["start"], stop + 1, 3600):
        folder = BOOK / "events" / str(t)
        terminal = t == stop and stop != intent["time"]
        keys = ["decision.json", "market.json", "funding.json"]
        entry = [read(folder / k) if not terminal or k == "market.json" else None for k in keys]
        events.append((t, *entry, terminal))
        proofs[str(t)] = {k: digest(folder / k) for k in keys if not terminal or k == "market.json"}
    return intent, trial, events, proofs


def replay(uid, version, intent, trial, events, stop):
    truth = read(BOOK / uid / "paper.json")
    symbol = intent["asset"]
    when = intent["time"]
    model = read(BOOK / uid / "model.json")
    state = new_account(model, trial["versions"][uid], trial["start"])
    positions = []
    notional = cost = funded = 0.0
    with TemporaryDirectory() as tmp:
        for t, signal, market, payment, terminal in events:
            advance(state, Path(tmp), uid, signal, market, payment, terminal)
            if t == when:
                plan = state["forecasts"][-1]["allocation"]
                if plan["due"]:
                    return None
                expected, amount, orders = trim(
                    state, uid, symbol, version, market["entries"], plan["volume"]
                )
                start = math.fsum(state["mark"]["nav"].values())
                positions.append([uid, version, utc(t), start, 0.0, 0.0])
            if t < when:
                continue
            close = math.fsum(state["mark"]["nav"].values())
            if t > when:
                positions.append([uid, version, utc(t), close, close - start, None])
            if terminal:
                continue
            notional = math.fsum(
                abs(pos["qty"]) * midpoint(market["entries"][s]["book"])
                for s, pos in state["positions"].items()
            )
            positions[-1][-1] = notional
    assert not state["invalid"] and all(not x["invalid"] for x in state["hours"])
    if not version:
        check(state, truth, stop)
    net = math.fsum(math.fsum(x["pnl"].values()) for x in state["hours"] if x["start"] >= when)
    assert math.isclose(net, close - start, abs_tol=1.0e-6)
    cost = math.fsum(z["fee"] for z in state["trades"] if when * 1000 <= z["ts"] < stop * 1000)
    funded = math.fsum(math.fsum(z["amounts"].values()) for z in state["charges"] if when <= z["time"] < stop)
    peak = state["capital"] + start
    dd = 0.0
    for row in positions:
        value = state["capital"] + row[3]
        peak = max(peak, value)
        dd = max(dd, 100 * (1 - value / peak))
    return (
        [
            uid,
            version,
            intent["actions"][version],
            len(positions) - 1,
            start,
            expected,
            amount,
            amount - expected,
            net,
            dd,
            cost,
            funded,
        ],
        orders,
        positions,
    )


def main(stop):
    intent, trial, events, proofs = evidence(stop)
    summaries = []
    orders = []
    series = []
    ineligible = []
    for uid in intent["cases"]:
        results = [replay(uid, v, intent, trial, events, stop) for v in range(4)]
        if not results[0]:
            assert all(x is None for x in results)
            ineligible.append(uid)
            continue
        base = results[0][0]
        diversified = results[3][0]
        for record, trades, values in results:
            assert abs(base[4] - record[4]) < 1.0e-6
            summaries.append([*record, record[8] - base[8], record[8] - diversified[8], record[9] - base[9]])
            series.extend(values)
            orders.extend(trades)
    folder = ROOT / "trim" / str(stop)
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for title, columns, rows in [
        (
            "summary",
            "账户 编号 动作 小时 减仓前累计收益 目标减仓额 实际减仓额 名义额偏差 后续净收益 后续回撤 已结算手续费 已结算资金费 相对不动 相对等额减仓 回撤变化",
            summaries,
        ),
        ("positions", "账户 编号 整点 累计收益 调整后收益 调仓后持仓额", series),
        (
            "trades",
            "账户 编号 合约 成交时刻 原数量 新数量 成交数量 中间价 成交价 手续费 价差滑点 减仓金额",
            orders,
        ),
    ]:
        f = folder / (title + ".csv")
        assert all(len(r) == len(columns.split()) for r in rows)
        write(
            f,
            columns.split(),
            [[(round(v, 8) or 0.0) if isinstance(v, float) else v for v in r] for r in rows],
        )
        files[f.name] = digest(f)
    frozen(
        folder / "evidence.json",
        dict(
            study=TAG,
            trial=TRIAL,
            through=stop,
            code=digest(Path(__file__)),
            rejected=ineligible,
            source=proofs,
            files=files,
        ),
    )
    print(utc(stop), len(summaries), len(series), len(orders), ineligible)
    print(
        [
            (r[1], round(r[6], 2), round(r[8], 4), round(r[-3], 4), round(r[-1], 4))
            for r in summaries
            if r[0] == "ridge-short"
        ]
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
