from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time, math, sys, json, hashlib
from datetime import datetime, timezone, timedelta
from sim.paper import executable
from sim.group_ledger import read
from sim.live_table import write
from sim.basket import utc, timestamp
from microstructure.watch import request, atomic_json

market = Path(sys.argv[1])
trials = Path("evaluations/live")
locations = [
    ("原账户", market, 24),
    ("同步模拟", market / "synchronized", 29),
    ("占比对照", trials / "adaptive", 4),
    ("分批对照", trials / "staggered", 8),
    ("相对收益对照", trials / "relative", 6),
    ("入选复核", trials / "confirmation", 4),
    ("持仓差异", trials / "disparity", 3),
    ("账户比例对照", trials / "participation", 4),
]
origin = timestamp("2026-12-26T15:00:00Z")
now = time.time()
bound = int(now) // 3600 * 3600
assert 60 < now - bound < 3400
states = []
for key, folder, count in locations:
    paths = sorted(folder.glob("*/paper.json"))
    assert len(paths) == count
    for f in paths:
        s = read(f)
        assert (
            not s["invalid"]
            and not s["deferred"]
            and s["mark"]["time"] == bound
            and not any(h["invalid"] for h in s["hours"] if h["start"] >= origin)
        )
        states.append((key, f.parent.name, s))
universe = {sym for _, _, s in states for sym, pos in s["positions"].items() if pos["qty"]}


def fresh(symbol):
    raw = request("perp", "depth", dict(symbol=symbol, limit=100))
    at = time.time_ns() // 1000000
    if not -2000 <= at - int(raw["E"]) < 15000:
        raise ValueError(symbol)
    return symbol, dict(raw, received=at)


with ThreadPoolExecutor(max_workers=2) as pool:
    books = dict(pool.map(fresh, sorted(universe)))
stop = time.time_ns() // 1000000
assert stop - min(b["received"] for b in books.values()) < 20000 and stop // 3600000 == bound // 3600
out = trials / "indicative" / str(stop)
out.mkdir(exist_ok=False, parents=True)
atomic_json(out / "market.json", books)
entries = []
per_symbol = []
for tag, name, s in states:
    costs = s["scenario"]["costs"]
    current = prior = common = basis = fees = 0.0
    for sym, pos in s["positions"].items():
        qty = pos["qty"]
        px = executable(books[sym], -qty, costs) if qty else 0.0
        reserve = abs(qty) * px * costs["commission"] * 1.0e-4
        val = pos["cash"] + qty * px - reserve
        pre = s["mark"]["nav"][sym]
        hours = [r for r in s["hours"] if r["start"] >= origin]
        assert len(hours) == (bound - origin) // 3600 and all(r["end"] <= bound for r in hours)
        previous = pre - math.fsum(r["pnl"][sym] for r in hours)
        fees += reserve
        current += val
        prior += pre
        common += val - previous
        per_symbol.append([tag, name, sym, qty, px, val, val - pre, val - previous])
    entries.append(
        [
            tag,
            name,
            utc(s["first"]),
            utc(bound),
            utc(stop // 1000),
            current,
            prior,
            current - prior,
            common,
            common / ((stop / 1000 - origin) / 3600),
            fees,
        ]
    )
entries.sort(key=lambda r: -r[8])
write(
    out / "estimated.csv",
    [
        "批次",
        "账户",
        "启动 UTC",
        "最近结算 UTC",
        "快照 UTC",
        "从启动起估算净收益",
        "从启动起已结算净收益",
        "当前小时估算新增净收益",
        "从共同时间起估算净收益",
        "共同区间每小时估算净收益",
        "已计入的预计退出手续费",
    ],
    entries,
)
write(
    out / "by-symbol.csv",
    ["批次", "账户", "合约", "数量", "期末估计价格", "估算净收益", "本小时新增", "共同区间估算收益"],
    per_symbol,
)
print(
    "snapshot",
    stop,
    "BJ",
    datetime.fromtimestamp(stop / 1000, timezone(timedelta(hours=8))).isoformat(),
    len(books),
    round((stop - now * 1000) * 0.001, 3),
)
for key in ["全部", *[t[0] for t in locations]]:
    rows = [v for v in entries if key == "全部" or v[0] == key]
    print(
        key,
        len(rows),
        "positive",
        sum(r[8] > 0 for r in rows),
        "avg",
        round(sum(r[8] for r in rows) / len(rows), 4),
        "per hour",
        round(sum(r[9] for r in rows) / len(rows), 4),
        "best",
        rows[0][1],
        round(rows[0][8], 3),
        "worst",
        round(rows[-1][8], 3),
        "this h",
        round(sum(r[7] for r in rows) / len(rows), 3),
        "start",
        sum(r[5] > 0 for r in rows),
    )


for r in entries[:9]:
    print(r[:2], round(r[8], 3), round(r[9], 4))
print("收到快照", stop)
