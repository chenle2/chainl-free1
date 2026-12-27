from pathlib import Path
import math
import sys
from sim.group_ledger import read, verify, frozen
from sim.regime_observation import digest
from sim.live_table import write
from sim.basket import utc
from sim.attribution import account, midpoint
from sim.loss_attribution import cycle
from sim.paper import closing_books

ROOT = Path("evaluations/live/forward")
HOME = ROOT.parent / "forward-desk"
SOURCE = HOME / "theses/allocation-1798336800.json"
BASE = "base-relative"
CANDIDATE = "regime-half"
PAIRS = [
    ("regime-half", BASE),
    ("blend-half", BASE),
    ("blend-third", BASE),
    ("paired-third", BASE),
    ("relative-ratio-buffer", "positions-6h"),
    ("positions-6h", "positions-24h"),
    ("positions-12h", "positions-24h"),
    ("global-accounts-buffer", "global-accounts"),
    ("growth-short", "ridge-short"),
    ("ridge-short", "equal-short"),
    ("rate-short", "equal-short"),
    ("positions-6h", "global-accounts"),
]


def result(t):
    assert digest(SOURCE) == "987a12ce72699b32f3617bb45b0cf52cb30404cabfb7eaa0cbcb4f64ff277018"
    hypothesis = read(SOURCE)
    start = hypothesis["time"]
    folder = HOME / "results" / str(t)
    folder.mkdir(exist_ok=True, parents=True)
    snapshot = verify(ROOT)
    definition = read(ROOT / "trial.json")
    assert snapshot["through"] == t and t > start and start == definition["start"]
    assert digest(ROOT / f"events/{start}/decision.json") == hypothesis["decision"]
    hours = (t - start) // 3600
    beginning = closing_books(ROOT, start)
    first_entries = read(ROOT / "events" / str(start) / "market.json")["entries"]
    close = closing_books(ROOT, t)
    records = {}
    assets = {}
    positions = {}
    opening = {}
    times = []
    history = {}
    for label in definition["versions"]:
        state = read(ROOT / label / "paper.json")
        ledger = cycle(ROOT / label, None)
        assert len(ledger) == hours
        effects, total = account(ROOT / label, state, start, t, beginning, close)
        assert total.missing == 0 and math.isclose(sum(r["net"] for r in ledger), total.net, abs_tol=1.0e-6)
        names = definition["symbols"]
        for s in names:
            per = [trade for trade in state["trades"] if trade["symbol"] == s]
            quantity = math.fsum(x["quantity"] for x in per if x["ts"] < t * 1000)
            initial = math.fsum(x["quantity"] for x in per if x["ts"] < (start + 3600) * 1000)
            positions[label, s] = quantity * midpoint(close[s])
            opening[label, s] = initial * midpoint(first_entries[s]["book"])
        assert all(
            x["method"] == "共享调仓盘口"
            and x["parts"]["timing"] is None
            and x["parts"]["implementation"] is None
            for x in ledger
        )
        parts = {
            k: math.fsum(x["parts"][k] for x in ledger)
            for k in ("direction", "selection", "size", "spread", "fee", "funding", "reserve")
        }
        assert abs(sum(parts.values()) - total.net) < 1.0e-6
        history[label] = [x["net"] for x in ledger]
        records[label] = (total, parts)
        assets[label] = effects
        for trade in state["trades"]:
            if trade["ts"] >= t * 1000:
                continue
            ts = trade["ts"] // 3600000 * 3600
            market = read(ROOT / "events" / str(ts) / "market.json")
            q = trade["quantity"]
            s = trade["symbol"]
            item = market["entries"][s]
            assert trade["ts"] == item["time"]
            times.append(
                [
                    label,
                    utc(ts),
                    s,
                    trade["ts"],
                    item["book"]["E"],
                    trade["ts"] - item["book"]["E"],
                    trade["ts"] - ts * 1000 - 5000,
                    q,
                    trade["price"],
                    trade["fee"],
                    q * (midpoint(item["book"]) - midpoint(market["before"][s])),
                ]
            )
    entries = []
    instruments = []
    report = {}
    for uid, benchmark in PAIRS:
        x, first = records[uid]
        y, second = records[benchmark]
        totals = {k: first[k] - second[k] for k in first}
        gain = x.net - y.net
        assert abs(math.fsum(totals.values()) - gain) < 1.0e-6
        pair = {}
        for s in definition["symbols"]:
            v = assets[uid][s]
            w = assets[benchmark][s]
            pair[s] = v.net - w.net
            instruments.append(
                [
                    uid,
                    benchmark,
                    s,
                    opening[uid, s] - opening[benchmark, s],
                    positions[uid, s] - positions[benchmark, s],
                    v.price_pnl + v.spread - w.price_pnl - w.spread,
                    v.spread - w.spread,
                    v.fee - w.fee,
                    v.funding - w.funding,
                    v.reserve - w.reserve,
                    pair[s],
                ]
            )
        assert math.isclose(math.fsum(pair.values()), gain, abs_tol=1.0e-6)
        high = max(pair, key=pair.get)
        low = min(pair, key=pair.get)
        gaps = [v - u for v, u in zip(history[uid], history[benchmark], strict=True)]
        saved = math.fsum(v for v, k in zip(gaps, history[benchmark], strict=True) if k < 0)
        entries.append(
            [
                uid,
                benchmark,
                hours,
                x.net,
                y.net,
                gain,
                gain / hours,
                saved,
                gain - saved,
                sum(v > 1.0e-6 for v in gaps),
                sum(v < -1.0e-6 for v in gaps),
                *list(totals.values()),
                high,
                pair[high],
                low,
                pair[low],
            ]
        )
        report[uid + "/" + benchmark] = dict(
            new=x.net,
            base=y.net,
            delta=gain,
            price=totals,
            contracts=pair,
            saved=saved,
            opportunity=gain - saved,
        )
    fields = [
        "候选",
        "基准",
        "小时",
        "候选净收益",
        "基准净收益",
        "变化",
        "每小时变化",
        "基准亏损小时增益",
        "基准盈利与持平小时增益",
        "改善小时",
        "下降小时",
        "市场方向增量",
        "选币增量",
        "仓位增量",
        "价差滑点影响增量",
        "手续费影响增量",
        "资金费影响增量",
        "退出估价影响增量",
        "最高贡献合约",
        "最高贡献",
        "最低贡献合约",
        "最低贡献",
    ]
    targets = {}
    for key, title, values in [
        ("paired", fields, entries),
        (
            "paired-assets",
            [
                "候选",
                "基准",
                "合约",
                "首小时建仓名义差",
                "期末持仓名义差",
                "中间价损益差",
                "买卖价差和滑点支出差",
                "手续费支出差",
                "资金费支出差",
                "退出估价成本差",
                "净收益增量",
            ],
            instruments,
        ),
        (
            "paired-time",
            [
                "账户",
                "生效时间",
                "合约",
                "接收时间毫秒",
                "成交盘口事件毫秒",
                "本机接收减行情事件毫秒",
                "扣除设定等待后的毫秒数",
                "数量",
                "成交价",
                "手续费",
                "整点前估值至调仓盘口的中间价变动支出",
            ],
            times,
        ),
    ]:
        file = folder / (key + ".csv")
        assert all(len(r) == len(title) for r in values)
        write(file, title, values)
        targets[file.name] = digest(file)
    path = folder / "paired.json"
    frozen(
        path,
        dict(
            plan=digest(SOURCE),
            stamp=t,
            through=utc(t),
            data=report,
            files=targets,
            status=digest(ROOT / "status.json"),
        ),
    )
    print(utc(t), hours, len(entries), len(times), digest(path))
    print(entries[0])
    print([(v[0], v[1], round(v[5], 4)) for v in entries[4:]])


if __name__ == "__main__":
    result(int(sys.argv[1]))
