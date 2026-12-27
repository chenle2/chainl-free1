from pathlib import Path
from collections import Counter
import math
import sys
from sim.group_ledger import read, frozen, verify
from sim.execution_lag import assess, quote_matrix, DELAYS
from sim.book_receipt import validate
from sim.basket import utc
from sim.paper import executable
from sim.attribution import midpoint
from sim.regime_observation import digest
from sim.live_table import write
from decision_archive import table
from delay_quotes import PLAN, PATH, HOME, DELAY, METHOD, FIRST, TARGET, names


def fill(q, s, book, plan, cost):
    ref = midpoint(book)
    ratio = abs(q) * ref / max(1.0, plan["volume"][s] * 0.001)
    factors = dict(cost, slippage=cost["slippage"] * (1.0 + math.sqrt(ratio)))
    price = executable(book, q, factors)
    charge = abs(q) * price * cost["commission"] * 0.0001
    return price, charge, q * price + charge


def available(t):
    sources = {}
    real = {}
    trial = read(PATH / "trial.json")
    assert verify(PATH)["through"] >= t
    assert digest(PLAN) == METHOD and trial["delay"] == 5
    where = PATH / "events" / str(t)
    plan = read(where / "decision.json")
    data = read(where / "market.json")
    for f in ("decision.json", "market.json"):
        sources[f] = digest(where / f)
    for name in trial["versions"]:
        ledger = read(PATH / name / "paper.json")
        deals = [r for r in ledger["trades"] if t * 1000 <= r["ts"] < (t + 3600) * 1000]
        if not deals:
            continue
        real[name] = (name, deals)
    if t == TARGET[0]:
        folder = HOME.parent / "weak-long" / str(t)
        proof = read(folder / "check.json")
        assert proof["through"] == t and proof["files"]["orders.csv"] == digest(folder / "orders.csv")
        sources["optional"] = digest(folder / "check.json")
        for row in table(folder / "orders.csv"):
            label = "weak-" + row["编号"]
            _, trades = real.setdefault(label, ("rate", []))
            trades.append(
                dict(
                    symbol=row["合约"],
                    ts=int(row["成交时刻"]),
                    quantity=float(row["新数量"]) - float(row["原数量"]),
                    fee=float(row["手续费"]),
                    price=float(row["成交价"]),
                )
            )
    archive = HOME / str(t)
    quote = archive / "top.json"
    top = read(quote)
    assert top["first"] == t and top["window"] == 20 and top["end"] == t + 3600
    sources["top"] = digest(quote)
    depth = {}
    if t != FIRST:
        for seconds in DELAY:
            f = archive / (str(seconds) + ".json")
            s = read(f)
            assert (
                s["plan"] == METHOD
                and s["at"] == t
                and s["delay"] == seconds
                and s["script"] == digest(Path(__file__).with_name("delay_quotes.py"))
            )
            assert s["main"] in (sources["market.json"], None)
            assert set(s["quotes"]) == set(names(t))
            depth[seconds] = s["quotes"]
            sources[f.name] = digest(f)
    return data, plan, real, sources, quote_matrix(top), depth


def measure(t):
    data, plan, real, proof, quote, depth = available(t)
    folder = HOME / str(t)
    comparisons = []
    arrivals = []
    summary = []
    recorded = []
    complete = Counter()
    for label, (uid, trades) in real.items():
        alloc = plan["targets"][uid]
        costs = read(PATH / uid / "model.json")["scenario"]["costs"]
        cases = []
        assert len({x["symbol"] for x in trades}) == len(trades)
        for deal in trades:
            s = deal["symbol"]
            entry = data["entries"][s]
            assert entry["time"] == deal["ts"] and alloc["rate"]
            px, commission, actual = fill(deal["quantity"], s, entry["book"], alloc, costs)
            tolerance = 1.0e-8 if label.startswith("weak-") else 1.0e-10
            assert abs(deal["price"] - px) <= tolerance and abs(deal["fee"] - commission) <= tolerance
            reported = dict(deal, fee=commission, price=px)
            offsets = assess(quote, 20, reported, t, alloc, costs, 15000)
            canonical = entry["time"] - t * 1000
            age = entry["time"] - entry["book"]["E"]
            recorded.append(
                [
                    label,
                    s,
                    plan["issued_ms"],
                    t * 1000,
                    entry["book"]["E"],
                    entry["time"],
                    age,
                    canonical - 5000,
                    deal["quantity"],
                    px,
                    commission,
                    actual,
                ]
            )
            row = {}
            for lag, values in offsets.items():
                book = quote.get((t, lag, s))
                tag = "一档", lag
                price = values.get("price")
                delta = values.get("edge")
                stamp = book[0] if book else None
                arrived = book[-1] if book else None
                row[tag] = delta
                comparisons.append([label, s, *tag, values["status"], stamp, arrived, price, delta])
            for lag, markets in depth.items():
                item = markets.get(s, {})
                status = item.get("status", "未安排采集")
                alternative = delta = None
                if status == "可比":
                    validate(item, t, s, item["time"])
                    at = (t + lag) * 1000
                    assert (
                        at <= item["sent"] <= item["time"] < at + 20000
                        and at <= item["book"]["E"] < at + 20000
                    )
                    assert item["elapsed_ns"] >= 0
                    try:
                        alternative, _, charge = fill(deal["quantity"], s, item["book"], alloc, costs)
                        delta = actual - charge
                    except ValueError as error:
                        if "可见深度不足" not in str(error):
                            raise
                        status = "深度不足"
                tag = "百档", lag
                row[tag] = delta
                comparisons.append(
                    [
                        label,
                        s,
                        *tag,
                        status,
                        item.get("time"),
                        item.get("book", {}).get("E"),
                        alternative,
                        delta,
                    ]
                )
            cases.append(row)
        for title, times in (("一档", DELAYS), ("百档", tuple(depth))):
            if not times:
                continue
            same = [r for r in cases if all(r[title, i] is not None for i in times)]
            full = len(same) == len(cases)
            for lag in times:
                subset = [r[title, lag] for r in cases if r[title, lag] is not None]
                effect = math.fsum(r[title, lag] for r in same) if same else None
                total = math.fsum(subset) if subset else None
                summary.append(
                    [label, title, lag, len(cases), len(same), len(subset), effect, total, int(full)]
                )
            complete[title] += len(same)
    for lag, items in depth.items():
        for s, row in items.items():
            first = row.get("sent")
            last = row.get("time")
            ms = row.get("book", {}).get("E")
            elapsed = row.get("elapsed_ns")
            arrivals.append(
                [
                    s,
                    lag,
                    row["status"],
                    first,
                    ms,
                    last,
                    first - (t + lag) * 1000 if first else None,
                    elapsed / 1.0e6 if elapsed is not None else None,
                    last - ms if ms and last else None,
                ]
            )
    files = {}
    for f, names_out, table_rows in [
        (
            "observed",
            "账户 合约 计划出具毫秒 整点毫秒 原盘口毫秒 原成交毫秒 原行情时差 扣预设等待后用时 数量 成交价 手续费 成交支出",
            recorded,
        ),
        (
            "alternatives",
            "账户 合约 报价档数 预设秒 状态 接收毫秒 盘口毫秒 备选成交价 相对原成交净收益增量",
            comparisons,
        ),
        (
            "summary",
            "账户 报价档数 预设秒 交易数 全时点可比数 单时点可比数 全时点可比净增量 单时点可比净增量 完整订单",
            summary,
        ),
        (
            "receipts",
            "合约 设定秒 状态 请求毫秒 交易所毫秒 接收毫秒 扣设定等待发起毫秒 请求耗时毫秒 盘口到达时间差",
            arrivals,
        ),
    ]:
        file = folder / (f + ".csv")
        assert all(len(r) == len(names_out.split()) for r in table_rows)
        write(
            file,
            names_out.split(),
            [[(round(v, 10) or 0.0) if isinstance(v, float) else v for v in r] for r in table_rows],
        )
        files[file.name] = digest(file)
    frozen(
        folder / "verification.json",
        dict(plan=METHOD, code=digest(Path(__file__)), at=t, sources=proof, files=files),
    )
    print(utc(t), len(real), len(recorded), len(arrivals), dict(complete))
    print(Counter(r[4] for r in comparisons))


if __name__ == "__main__":
    measure(int(sys.argv[1]))
