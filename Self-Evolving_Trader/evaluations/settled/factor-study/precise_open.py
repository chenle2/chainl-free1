from pathlib import Path
import hashlib, json, math
from collections import Counter
from sim.attribution import midpoint
from sim.group_ledger import read, verify, frozen
from sim.regime_observation import digest
from sim.basket import utc
from sim.rate_audit import write_csv
from sim.trader_view import checksum

ROOT = Path("evaluations/live/forward")
D = ROOT.parent / "forward-desk"
T = 1798336800


def inspect():
    results = verify(ROOT)
    assert results["through"] >= T
    spec = read(ROOT / "trial.json")
    folder = ROOT / "events" / str(T)
    plan = read(folder / "decision.json")
    proof = read(ROOT / "witness" / f"{T}.json")
    assert digest(folder / "decision.json") == proof["decision"] and proof["received"] < T * 1000
    event = read(folder / "market.json")
    stats = []
    rows = []
    classes = {}
    coverage = set()
    for name in spec["versions"]:
        account = read(ROOT / name / "paper.json")
        trades = [v for v in account["trades"] if T * 1000 <= v["ts"] < (T + 3600) * 1000]
        sizes = dict.fromkeys(spec["symbols"], 0.0)
        planned = plan["targets"][name]["weights"]
        assert plan["targets"][name]["due"] and len(trades) > 0
        fee = slip = timing = 0.0
        for item in trades:
            s = item["symbol"]
            f = event["entries"][s]
            coverage.add(s)
            quote = midpoint(f["book"])
            prior = midpoint(event["before"][s])
            assert item["ts"] == f["time"] and item["target"] * item["quantity"] >= 0
            q = item["quantity"]
            nominal = q * quote
            sizes[s] += nominal
            stamp = item["ts"]
            impact = q * (item["price"] - quote)
            wait = q * (quote - prior)
            assert impact >= -1.0e-9
            fee += item["fee"]
            slip += impact
            timing += wait
            rows.append(
                [
                    name,
                    s,
                    planned[s],
                    q,
                    item["price"],
                    nominal,
                    item["fee"],
                    impact,
                    wait,
                    stamp,
                    stamp - T * 1000,
                    stamp - f["book"]["E"],
                    item["book_sha256"],
                ]
            )
        complete = {s: round(v, 8) for s, v in sizes.items()}
        key = checksum(complete)
        if key not in classes:
            classes[key] = len(classes) + 1
        group = classes[key]
        stats.append(
            [
                name,
                len(trades),
                group,
                math.fsum(map(abs, planned.values())),
                math.fsum(planned.values()),
                math.fsum(map(abs, sizes.values())),
                math.fsum(sizes.values()),
                fee,
                slip,
                timing,
            ]
        )
    times = [r[10] for r in rows]
    status = dict(
        time=T,
        trial=digest(ROOT / "trial.json"),
        market=digest(folder / "market.json"),
        orders=len(rows),
        distinct=len(classes),
        assets=len(coverage),
        fills=len(stats),
        delay=[min(times), max(times)],
    )
    D.mkdir(exist_ok=True)
    write_csv(
        D / "checked-open.csv",
        [
            "账户",
            "成交笔数",
            "同仓组",
            "目标总占比",
            "目标净占比",
            "成交中间价总额",
            "成交中间价净额",
            "已付手续费",
            "相对成交中间价成本",
            "下单前后价格影响支出",
        ],
        stats,
    )
    write_csv(
        D / "checked-open-legs.csv",
        [
            "账户",
            "合约",
            "初始权重",
            "数量",
            "成交价",
            "中间价名义额",
            "手续费",
            "价差和滑点",
            "下单前后价格影响支出",
            "成交时间",
            "距整点毫秒",
            "行情到达差毫秒",
            "成交摘要",
        ],
        rows,
    )
    frozen(
        D / "checked-open.json",
        dict(status, records=digest(D / "checked-open.csv"), legs=digest(D / "checked-open-legs.csv")),
    )
    print(status)
    print([(r[0], r[2], round(r[5]), round(r[6]), round(r[7] + r[8], 4)) for r in stats])


if __name__ == "__main__":
    inspect()
