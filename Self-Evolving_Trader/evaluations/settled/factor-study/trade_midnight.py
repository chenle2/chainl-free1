from __future__ import annotations
import httpx, os, csv
import numpy as np
import pandas as pd
from cross_tapes import OUT, AGG, INDIVIDUAL, raw_archive, grouped, read, utc, timestamp, digest, frozen
from sim.rate_audit import write_csv


def main():
    table = pd.read_csv(OUT / "raw-full-matched.csv")
    current = table[table.前一日归属 > 0]
    summary = []
    sources = []
    with httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], trust_env=False, timeout=58.0) as c:
        for s, day, n in current[["合约", "日期", "前一日归属"]].itertuples(index=False):
            previous = utc(timestamp(day) - 86400)[:10]
            old, signature = raw_archive(c, s, previous)
            received = grouped(c, s, previous)
            sources.append([s, day, previous, signature["sha256"], received["digest"]])
            with pd.read_csv(AGG / f"{s}-aggTrades-{previous}.zip", chunksize=100000) as chunks:
                for chunk in chunks:
                    group = chunk.iloc[-1]
            begin = int(group.first_trade_id)
            end = int(group.last_trade_id)
            with pd.read_csv(old, chunksize=150000) as blocks:
                part = pd.concat([v[(v.id >= begin) & (v.id <= end)] for v in blocks], ignore_index=True)
            nextday = pd.read_csv(INDIVIDUAL / f"{s}-trades-{day}.zip", nrows=int(n) + 1)
            print(s, day, begin, end, nextday.id.values.tolist(), flush=True)
            assert nextday.id.iloc[n] > end and nextday.id.iloc[n - 1] == end
            matched = nextday.iloc[:n]
            combined = pd.concat([part, matched], ignore_index=True)
            assert (combined.price == group.price).all() and (
                combined.is_buyer_maker == group.is_buyer_maker
            ).all()
            assert combined.id.is_monotonic_increasing and not combined.id.duplicated().any()
            assert combined.id.iloc[0] == begin and combined.time.iloc[0] == group.transact_time
            assert abs(combined.qty.sum() - group.quantity) < 1.0e-7
            summary.append(
                [
                    s,
                    day,
                    n,
                    begin,
                    end,
                    float(group.quantity),
                    float(part.qty.sum()),
                    float(matched.qty.sum()),
                    int(combined.time.iloc[0]),
                    int(combined.time.iloc[-1]),
                ]
            )
    write_csv(
        OUT / "raw-adjacent.csv",
        [
            "合约",
            "日期",
            "延续笔数",
            "首个编号",
            "末个编号",
            "聚合数量",
            "前日数量",
            "当日数量",
            "开始毫秒",
            "结束毫秒",
        ],
        summary,
    )
    frozen(
        OUT / "raw-adjacent.json",
        dict(
            references=sources, previous=digest(OUT / "raw-full.json"), proof=digest(OUT / "raw-adjacent.csv")
        ),
    )
    print(summary)


if __name__ == "__main__":
    main()
