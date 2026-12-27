from __future__ import annotations
import httpx, os
import numpy as np
import pandas as pd
from cross_tapes import OUT, AGG, INDIVIDUAL, raw_archive, grouped, read, utc, timestamp, digest, frozen, DATA
from sim.rate_audit import write_csv


def seam(client, s, d, previous):
    middle = timestamp(d) if previous else timestamp(d) + 86400
    pre = utc(middle - 86400)[:10]
    after = utc(middle)[:10]
    file = AGG / f"{s}-aggTrades-{pre}.zip"
    receipt = grouped(client, s, pre)
    with pd.read_csv(file, chunksize=130000) as groups:
        for chunk in groups:
            g = chunk.iloc[-1]
    begin = int(g.first_trade_id)
    end = int(g.last_trade_id)
    old, ref = raw_archive(client, s, pre)
    new, now = raw_archive(client, s, after)
    with pd.read_csv(old, chunksize=200000) as blocks:
        initial = pd.concat(
            [frame[(frame.id >= begin) & (frame.id <= end)] for frame in blocks], ignore_index=True
        )
    later = pd.read_csv(new, nrows=1000)
    suffix = later[later.id <= end]
    assert 0 < len(suffix) < len(later)
    total = pd.concat([initial, suffix], ignore_index=True)
    assert (
        total.id.is_monotonic_increasing
        and not total.id.duplicated().any()
        and total.id.iloc[0] == begin
        and total.id.iloc[-1] == end
    )
    assert (total.price == g.price).all() and (total.is_buyer_maker == g.is_buyer_maker).all()
    assert abs(total.qty.sum() - g.quantity) < 1.0e-7 and total.time.iloc[0] == g.transact_time
    return [
        s,
        d,
        pre,
        after,
        begin,
        end,
        len(initial),
        len(suffix),
        int(total.time.iloc[0]),
        int(total.time.iloc[-1]),
        float(g.quantity),
        float(initial.qty.sum()),
        float(suffix.qty.sum()),
        ref["sha256"],
        now["sha256"],
        receipt["digest"],
    ]


def main():
    ref = OUT / "raw-2023.json"
    meta = read(ref)
    assert all(digest(OUT / n) == sha for n, sha in meta["evidence"].items())
    pending = pd.read_csv(OUT / "raw-2023-conflicts.csv")
    rows = []
    with httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], trust_env=False, timeout=55.0) as c:
        for r in pending.itertuples(index=False, name=None):
            assert r[5] in (1, 2)
            entry = seam(c, r[0], r[1], r[5] == 2)
            assert (r[5] == 2 and entry[4] <= r[2] <= entry[5] and abs(entry[12] - r[10]) < 1e-7) or (
                r[5] == 1 and entry[4] == r[2] and entry[5] == r[3] and abs(entry[11] - r[10]) < 1e-7
            )
            print(entry[:13], flush=True)
            rows.append(entry)
    out = OUT / "midnight-2023.csv"
    write_csv(
        out,
        [
            "合约",
            "日期",
            "开始日期",
            "结束日期",
            "首笔",
            "尾笔",
            "前日笔数",
            "当日笔数",
            "起始",
            "终止",
            "总量",
            "前日量",
            "次日量",
            "前档案",
            "后档案",
            "聚合成交",
        ],
        rows,
    )
    frozen(OUT / "midnight-2023.json", dict(prior=digest(ref), table=digest(out), joints=len(rows)))


if __name__ == "__main__":
    main()
