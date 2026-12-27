import csv, math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np

from assemble import ROOT, POOLS
from sim.basket import timestamp, utc
from sim.group_ledger import read
from sim.rate_fit import sample, month_edges, friction
from sim.rate_audit import write_csv
from sim.regime_observation import digest

HOME = ROOT / "iteration/activity"
SPEC = read(HOME / "regime-rule.json")
SITUATIONS = ("同向下跌", "同向上涨", "方向不一致")
CHARGES = ((4, 1, 5), (10, 3, 5), (4, 1, 5))
LABELS = ("常规", "加成本", "延迟一小时")


def run(params):
    bounds, rows = params
    a, b = bounds
    v, first = sample(POOLS[int(utc(a)[:4])], "20", a, b)
    p = v.panel
    output = []
    tick = np.broadcast_to(p.ticks, p.open.shape)
    btc = p.symbols.index("BTCUSDT")
    for row in rows:
        cur = timestamp(row[1])
        i = first + (cur - a) // 3600
        slot = i - 1 - SPEC["lag"]
        assert p.time[i] == cur and int(row[10]) == 6 and row[11] == "常规"
        j = p.symbols.index(row[2])
        lagged = np.log(p.close[slot] / p.close[slot - SPEC["window"]])
        med = float(np.median(lagged))
        state = 0 if max(lagged[btc], med) < 0 else 1 if min(lagged[btc], med) > 0 else 2
        for k, (spread, slip, commission) in enumerate(CHARGES):
            offset = int(k == 2)
            t = i + offset
            end = t + SPEC["horizon"]
            op = p.open[t, j]
            exit_ = p.open[end, j]
            quantity = v.step[j] * math.floor(500.0 / p.open[i, j] / v.step[j] + 1.0e-9)
            limit = abs(quantity * op)
            if quantity < v.minimum[j] or limit < v.min_amount[j] or limit > v.volume[slot, j] * 0.0025:
                continue
            first_fee = friction(limit, op, tick[t, j], v.volume[slot, j], spread, slip, commission)
            last_fee = friction(
                quantity * exit_, exit_, tick[end, j], v.volume[end - 2, j], spread, slip, commission
            )
            cost = first_fee + last_fee
            gross = quantity * (op - exit_)
            carry = quantity * p.funding[t + 1 : end + 1, j].sum()
            net = gross + carry - cost
            move = p.open[end] / p.open[t] - 1.0
            market = limit * float(np.mean(move))
            reference = limit * float(move[btc])
            current = 0.0
            trajectory = []
            for m in range(t + 1, end + 1):
                mark = p.open[m, j]
                current += quantity * p.funding[m, j]
                reserve = friction(
                    quantity * mark, mark, tick[m, j], v.volume[m - 2, j], spread, slip, commission
                )
                trajectory.append(quantity * (op - mark) + current - first_fee - reserve)
            assert abs(trajectory[-1] - net) < 1.0e-6
            output.append(
                dict(
                    when=int(p.time[t]),
                    start=cur,
                    end=int(p.time[end]),
                    symbol=row[2],
                    state=state,
                    cost=k,
                    units=quantity,
                    exposure=limit,
                    gross=gross,
                    carry=carry,
                    fees=cost,
                    net=net,
                    btc=gross + reference,
                    basket=gross + market,
                    path=[float(x) for x in trajectory],
                    median=med,
                    btc_move=float(lagged[btc]),
                )
            )
    return output


def evaluate(rows, begin, end, state, k):
    hours = (end - begin) // 3600
    pnl = np.zeros(hours)
    active = {}
    chosen = []
    occupied = np.zeros(hours)
    skipped = 0
    for row in rows:
        if not begin <= row["when"] < end or row["cost"] != k or (state == 1 and row["state"] != 0):
            continue
        name = row["symbol"]
        t = row["when"]
        active = {sym: u for sym, u in active.items() if u > t}
        if name in active or len(active) >= SPEC["positions"]:
            skipped += 1
            continue
        active[name] = row["end"]
        chosen.append(row)
        start = (t - begin) // 3600
        pnl[start : start + 6] += np.diff([0, *row["path"]])
        occupied[start : start + 6] += 1
    assert occupied.max() <= 10 and math.isclose(pnl.sum(), sum(row["net"] for row in chosen), abs_tol=1e-6)
    net = 10000.0 + np.r_[0, pnl.cumsum()]
    dd = np.max(1.0 - net / np.maximum.accumulate(net))
    assert net.min() > 0
    return [
        utc(begin),
        utc(end),
        ("所有事件", "同向下跌")[state],
        LABELS[k],
        hours,
        len(chosen),
        skipped,
        pnl.sum(),
        pnl.mean(),
        dd,
        int(occupied.max()),
        np.count_nonzero(occupied),
        *[sum(row[z] for row in chosen) for z in ("gross", "fees", "carry", "btc", "basket")],
    ]


def main():
    assert (
        digest(HOME / "regime-rule.json")
        == "43425f8fa6366ba15e0ab5e774bb8a98c0e88ad2ca6851bcb7cf45036a8f797a"
    )
    assert digest(HOME / "trades.csv") == SPEC["prior"]
    with (HOME / "trades.csv").open(encoding="utf-8-sig") as stream:
        raw = [
            r for r in list(csv.reader(stream))[1:] if r[3] == "双条件" and r[10] == "6" and r[11] == "常规"
        ]
    assert len(raw) == 487
    a, b = timestamp("2023-01-01"), timestamp("2026-12-25")
    work = [((x, y), [r for r in raw if r[0] == utc(x)[:7]]) for x, y in month_edges(a, b)]
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        records = sum(list(pool.map(run, work)), [])
    records.sort(key=lambda r: (r["when"], r["symbol"]))
    years = [
        (timestamp(str(i) + "-01-01"), min(b, timestamp(str(i + 1) + "-01-01"))) for i in range(2023, 2027)
    ]
    table = [
        evaluate(records, begin, end, st, k)
        for begin, end in years + [(a, b)]
        for st in range(2)
        for k in range(3)
    ]
    write_csv(
        HOME / "regime.csv",
        [
            "起点",
            "终点",
            "持仓方式",
            "执行",
            "总小时",
            "成交",
            "未成交",
            "净收益",
            "每小时",
            "回撤",
            "最大并发",
            "占用小时",
            "价格",
            "费用",
            "资金费",
            "减去同名义BTC空头价格收益",
            "减去同名义等权空头价格收益",
        ],
        table,
    )
    detail = []
    for year in range(2023, 2027):
        for state, name in enumerate(SITUATIONS):
            items = [
                r
                for r in records
                if int(utc(r["when"])[:4]) == year and r["state"] == state and r["cost"] == 0
            ]
            detail.append(
                [
                    year,
                    name,
                    len(items),
                    *[sum(r[k] for r in items) for k in ("gross", "fees", "carry", "net", "btc", "basket")],
                ]
            )
    write_csv(
        HOME / "regime-parts.csv",
        [
            "年份",
            "状态",
            "事件数",
            "价格",
            "费用",
            "资金费",
            "净收益",
            "减去BTC空头价格收益",
            "减去等权空头价格收益",
        ],
        detail,
    )
    keys = [
        "start",
        "when",
        "end",
        "symbol",
        "state",
        "cost",
        "units",
        "exposure",
        "gross",
        "carry",
        "fees",
        "net",
        "btc",
        "basket",
        "median",
        "btc_move",
    ]
    write_csv(HOME / "regime-paths.csv", keys, [[r[k] for k in keys] for r in records])
    print(len(records), Counter(r["cost"] for r in records))
    print("基线", table[-6])
    print("只看同向", table[-3])


if __name__ == "__main__":
    main()
