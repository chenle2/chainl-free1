from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import pandas as pd
import numpy as np
from sim.regime_observation import digest
from sim.basket import timestamp
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from record_2022 import day_path, HOME
from checking_tape_2022 import AUDIT, FIELDS, GROUP, settings


def verify(case):
    name, day, cases = case
    f = day_path(name, day, "trades")
    g = day_path(name, day, "aggTrades")
    item = next(r for r in read(HOME / "trades-evidence.json")["records"] if r[0] == name and r[1] == day)
    assert digest(f) == item[2]["sha"] and digest(g) == item[3]["sha"]
    considered = []
    with pd.read_csv(f, **settings(f, FIELDS), chunksize=190000) as blocks:
        for part in blocks:
            gap = part.price * part.qty - part.quote_qty
            for r in part[(gap >= 1.0) | (gap < -0.0000001)].itertuples():
                considered.append(
                    (
                        int(r.id),
                        float(r.price),
                        float(r.qty),
                        float(r.quote_qty),
                        int(r.time),
                        bool(r.is_buyer_maker),
                    )
                )
    assert len(considered) == cases
    by_id = {}
    with pd.read_csv(g, **settings(g, GROUP), chunksize=190000) as frames:
        for frame in frames:
            for rec in considered:
                trade = rec[0]
                if frame.first_trade_id.iloc[0] > trade or frame.last_trade_id.iloc[-1] < trade:
                    continue
                hit = frame[(frame.first_trade_id <= trade) & (frame.last_trade_id >= trade)]
                assert len(hit) == 1
                row = hit.iloc[0]
                assert row.price == rec[1] and row.quantity >= rec[2] and row.is_buyer_maker == rec[5]
                assert row.transact_time <= rec[4]
                by_id[trade] = (
                    int(row.agg_trade_id),
                    int(row.first_trade_id),
                    int(row.last_trade_id),
                    float(row.quantity),
                )
    assert len(by_id) == cases
    results = []
    day_values = np.load(AUDIT / f"{day}-{name}.npy", allow_pickle=False)
    for number, price, qty, quote, stamp, maker in considered:
        minute = (stamp // 1000 - timestamp(day)) // 60
        volume = day_values[minute, 4 + int(not maker)]
        notional = day_values[minute, 6 + int(not maker)]
        assert volume >= qty - 1.0e-8 and notional >= qty * price - 1.0e-6
        results.append(
            [
                name,
                day,
                number,
                stamp,
                price,
                qty,
                quote,
                qty * price,
                int(maker),
                *by_id[number],
                minute,
                volume,
                notional,
            ]
        )
    return results


def run():
    source = read(HOME / "quote-rounding.json")
    assert source["source"] == digest(HOME / "examined.json") and source["csv"] == digest(
        HOME / "quote-rounding.csv"
    )
    df = pd.read_csv(HOME / "quote-rounding.csv")
    jobs = [(r.合约, r.日期, int(r.单一精度未解释)) for r in df.itertuples() if r.单一精度未解释 > 0]
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        rows = [r for batch in pool.map(verify, jobs) for r in batch]
    assert len(rows) == source["summary"]["unresolved"]
    target = HOME / "exception-values.csv"
    write_csv(
        target,
        "合约 日期 逐笔编号 时间毫秒 价格 数量 原成交额 价乘量 买方挂单 聚合编号 起始编号 末尾编号 聚合数量 分钟 同侧分钟成交量 同侧分钟成交额".split(),
        rows,
    )
    frozen(
        HOME / "exception-review.json",
        dict(
            prior=digest(HOME / "quote-rounding.json"),
            count=len(rows),
            summary=digest(target),
            code=digest(Path(__file__)),
            rule="用逐笔价格乘数量复原对应分钟的实际成交额，并用聚合成交逐笔核验价格、方向与数量。保留原成交额字段差异。",
        ),
    )
    print([r[:8] for r in rows])


if __name__ == "__main__":
    run()
