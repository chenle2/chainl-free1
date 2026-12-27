from collections import defaultdict
from pathlib import Path
from sim.group_ledger import read, frozen
from sim.basket import utc
from sim.live_table import write
from sim.paper import funding_rates
from microstructure.funding import read_rates
from microstructure.watch import request
import math, sys


def audit(root, t):
    trials = Path("evaluations/live")
    out = trials / "funding-proof" / str(t)
    out.mkdir(parents=True, exist_ok=True)
    collection = [
        ("原账户", root),
        ("同步模拟", root / "synchronized"),
        ("占比对照", trials / "adaptive"),
        ("分批对照", trials / "staggered"),
    ]
    if (trials / "relative/status.json").exists() and read(trials / "relative/trial.json")["start"] <= t:
        locations = ("相对收益对照", trials / "relative")
        collection.append(locations)
    if (trials / "confirmation/status.json").exists() and read(trials / "confirmation/trial.json")[
        "start"
    ] <= t:
        collection.append(("入选复核对照", trials / "confirmation"))
    if (trials / "disparity/status.json").exists() and read(trials / "disparity/trial.json")["start"] <= t:
        collection.append(("大户持仓比", trials / "disparity"))
    if (trials / "participation/status.json").exists() and read(trials / "participation/trial.json")[
        "start"
    ] <= t:
        collection.append(("账户比例对照", trials / "participation"))
    accounts = [
        (batch, f.parent.name, read(f)) for batch, d in collection for f in sorted(d.glob("*/paper.json"))
    ]
    assert len(accounts) == {4: 65, 5: 71, 6: 75, 7: 78, 8: 82}[len(collection)]
    symbols = {k for _, _, s in accounts for k in s["positions"]}
    file = out / "rates.json"
    if not file.exists():
        raw = request(
            "perp", "fundingRate", dict(startTime=t * 1000, endTime=(t + 60) * 1000 - 1, limit=1000)
        )
        rows = read_rates(raw, symbols, t * 1000, (t + 60) * 1000)
        frozen(file, dict(time=t, symbols=sorted(symbols), rows=[list(r) for r in rows]))
    observed = {r[0]: r[1:] for r in read(file)["rows"]}
    assert len(observed) == len(read(file)["rows"])
    matches = 0
    for s, ms, k, mark in funding_rates(root, t, t + 60):
        if s not in symbols:
            continue
        assert s in observed and observed[s] == [ms, k, mark], s
        matches += 1
    base = read(root / "synchronized/events" / str(t) / "funding.json")
    for s, ms, k, mark in base["rows"]:
        assert observed[s] == [ms, k, mark]
    details = []
    stats = []
    seen = 0
    for batch, name, a in accounts:
        payments = [x for x in a["charges"] if x["time"] == t]
        assert len(payments) <= 1
        costs = payments[0]["amounts"] if payments else {}
        before = defaultdict(float)
        for trade in a["trades"]:
            if trade["ts"] < t * 1000:
                before[trade["symbol"]] += trade["quantity"]
        applicable = observed.keys() & a["positions"].keys()
        assert set(costs) <= applicable
        amounts = []
        for coin in sorted(applicable):
            ms, k, mark = observed[coin]
            size = before[coin]
            should = size * k * mark
            if not math.isclose(should, costs.get(coin, 0.0), rel_tol=1.0e-8, abs_tol=1.0e-7):
                raise ValueError((name, coin, size, should, costs.get(coin)))
            amounts.append(should)
            if abs(size) > 1.0e-10:
                seen += 1
                details.append([batch, name, utc(t), coin, size, k, mark, should, costs.get(coin, 0.0)])
        stats.append(
            [batch, name, utc(t), len(applicable), len(costs), math.fsum(amounts), math.fsum(costs.values())]
        )
    write(
        out / "accounts.csv",
        [
            "批次",
            "账户",
            "时间 UTC",
            "公布费率的合约数",
            "入账合约数",
            "按整点前持仓复算 USDT",
            "账本支出 USDT",
        ],
        stats,
    )
    write(
        out / "contracts.csv",
        [
            "批次",
            "账户",
            "时间 UTC",
            "合约",
            "调整前数量",
            "结算费率",
            "标记价格",
            "复算支出",
            "实际入账支出",
        ],
        details,
    )
    print(
        utc(t),
        "accounts",
        len(stats),
        "symbols",
        len(observed),
        "published",
        len(base["rows"]),
        "same sqlite",
        matches,
        "exposures",
        seen,
        "debit range",
        min(r[5] for r in stats),
        max(r[5] for r in stats),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]), int(sys.argv[2]))
