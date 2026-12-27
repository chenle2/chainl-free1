import sys
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from sim.group_ledger import advance, read, frozen
from sim.paper import new_account
from sim.basket import utc
from sim.live_table import write
from sim.attribution import account, midpoint
from sim.regime_observation import digest
from capital_control import BOOK, TRIAL, check, collect
from minute_table import OUT

PLAN = OUT / "forward-rebalance.json"
TAG = "726f218c50b439d16172b1f9ad2e9c956f00125ce8e8951b4102a5a58b9c6e70"
DEST = BOOK.parent / "forward-desk" / "rebalance"


def compare(stop):
    options = read(PLAN)
    assert digest(PLAN) == TAG and all(digest(OUT / k) == v for k, v in options["sources"].items())
    meta, events, refs = collect(stop)
    start = meta["start"]
    assert start * 1000 < options["issued_ms"] < (start + 21600) * 1000
    hours = (stop - start) // 3600
    assert hours in (1, 6, 7, 12)
    if stop < meta["end"]:
        path = BOOK / "events" / str(stop)
        signal = read(path / "decision.json")
        funding = read(path / "funding.json")
        for name in ("decision.json", "funding.json"):
            refs[str(stop)][name] = digest(path / name)
        events[stop] = (events[stop][0], signal, funding, False)
    initial = events[start][0]["before"]
    ending = events[stop][0]["before"]
    result = []
    changes = []
    orders = []
    attribution = []
    for uid, levels in options["cases"].items():
        model = read(BOOK / uid / "model.json")
        official = read(BOOK / uid / "paper.json")
        assert not model.get("reinvest") and model["threshold"] == 0.005 and levels[0] == 50
        for bp in levels:
            state = new_account(model, meta["versions"][uid], start)
            balance = {}
            with TemporaryDirectory() as tmp:
                target = Path(tmp)
                for t, (market, instruction, charge, terminal) in events.items():
                    proposal = None
                    if instruction:
                        expected = instruction["targets"][uid]
                        assert expected["threshold"] == 0.005
                        proposal = dict(instruction, targets={uid: dict(expected, threshold=bp / 1.0e4)})
                    advance(state, target, uid, proposal, market, charge, terminal)
                    if terminal:
                        continue
                    balance[t] = {s: p["qty"] for s, p in state["positions"].items()}
                contributions, total = account(target, state, start, stop, initial, ending)
                assert not total.missing and not any(r["invalid"] for r in state["hours"])
            if bp == 50:
                partial = dict(official, hours=[r for r in official["hours"] if r["end"] <= stop])
                check(state, partial, stop + 3600 if stop < meta["end"] else stop)
                benchmark = balance
                base = total
                control = contributions
            altered = []
            for t in balance:
                for s, new in balance[t].items():
                    old = benchmark[t][s]
                    if abs(old - new) <= 1.0e-9:
                        continue
                    price = midpoint(events[t][0]["entries"][s]["book"])
                    changes.append([uid, bp, utc(t), s, old, new, price, (new - old) * price, t < stop])
                    altered.append(t)
            first = min(altered) if altered else None
            pending = [r for r in state["trades"] if r["ts"] >= stop * 1000]
            for trade in state["trades"]:
                orders.append(
                    [
                        uid,
                        bp,
                        trade["ts"],
                        trade["symbol"],
                        trade["quantity"],
                        trade["price"],
                        trade["fee"],
                        int(trade["ts"] < stop * 1000),
                        trade["book_sha256"],
                    ]
                )
            delta = total.net - base.net
            price = total.price_pnl + total.spread - base.price_pnl - base.spread
            commission = total.fee - base.fee
            impact = total.spread - base.spread
            funding = total.funding - base.funding
            exit_cost = total.reserve - base.reserve
            assert abs(price - commission - impact - funding - exit_cost - delta) < 1.0e-6
            if first is None or first == stop:
                assert abs(delta) < 1.0e-6
            earlier = sum((h["end"] * 1000 <= options["issued_ms"]) for h in state["hours"])
            count = 0 if first is None else int((stop - first) // 3600)
            result.append(
                [
                    uid,
                    bp,
                    hours,
                    utc(first) if first is not None else "",
                    int(first * 1000 > options["issued_ms"]) if first is not None else None,
                    earlier,
                    count,
                    total.net,
                    delta,
                    delta / count if count else None,
                    price,
                    commission,
                    impact,
                    funding,
                    exit_cost,
                    total.count,
                    len(pending),
                    math.fsum(r["fee"] for r in pending),
                ]
            )
            for s, record in contributions.items():
                attribution.append(
                    [
                        uid,
                        bp,
                        s,
                        record.net,
                        record.net - control[s].net,
                        record.fee - control[s].fee,
                        record.spread - control[s].spread,
                    ]
                )
    folder = DEST / str(stop)
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for f, names, rows in [
        (
            "summary",
            "账户 基点 总小时 首次持仓不同时间 登记后触发 登记前已有结算小时 持仓出现差异后小时 净收益 净增量 差异后每小时增量 价格增量 手续费支出变化 价差滑点支出变化 资金费支出变化 退出成本变化 已结算成交数 新成交数 新手续费",
            result,
        ),
        ("positions", "账户 基点 时间 合约 原数量 新数量 中间价 名义持仓变化 已结算", changes),
        ("orders", "账户 基点 时间 合约 数量 成交价 手续费 已结算 盘口摘要", orders),
        ("assets", "账户 基点 合约 净收益 净增量 手续费变化 价差滑点变化", attribution),
    ]:
        file = folder / (f + ".csv")
        assert all(len(r) == len(names.split()) for r in rows)
        write(
            file,
            names.split(),
            [[(round(v, 8) or 0.0) if isinstance(v, float) else v for v in r] for r in rows],
        )
        files[file.name] = digest(file)
    frozen(
        folder / "result.json",
        dict(through=stop, method=TAG, trial=TRIAL, script=digest(Path(__file__)), sources=refs, files=files),
    )
    print(utc(stop), len(orders), len(changes), [(r[0], r[1], r[6], round(r[8], 5), r[16]) for r in result])


if __name__ == "__main__":
    compare(int(sys.argv[1]))
