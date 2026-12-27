from pathlib import Path
from tempfile import TemporaryDirectory
import sys, os, time
from zipfile import ZipFile
import numpy as np
import pandas as pd
import httpx
from sim.basket import utc, timestamp
from sim.group_ledger import frozen
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from microstructure.transactions import request_archive
from minute_table import month_table, OUT, DATA

SELECT = {
    2026: [
        ("HYPEUSDT", "2026-09-04T12:00:00Z"),
        ("EVAAUSDT", "2026-12-11T00:00:00Z"),
        ("LABUSDT", "2026-07-07T22:00:00Z"),
        ("SIRENUSDT", "2026-05-03T03:00:00Z"),
    ],
    2025: [
        ("BTCUSDT", "2025-01-17T21:00:00Z"),
        ("ETHUSDT", "2025-04-06T06:00:00Z"),
        ("SOLUSDT", "2025-09-12T12:00:00Z"),
    ],
    2024: [
        ("BTCUSDT", "2024-07-20T12:00:00Z"),
        ("ETHUSDT", "2024-04-18T06:00:00Z"),
        ("SOLUSDT", "2024-10-02T00:00:00Z"),
    ],
}


def extract(c, s, day, temporary):
    dest = DATA / f"trades-{s}-{day}.npz"
    if dest.exists():
        with np.load(dest, allow_pickle=False) as old:
            return str(old["checksum"]), old["quantity"], old["value"]
    key = f"{s}-aggTrades-{day}.zip"
    path = temporary / key
    url = f"https://data.binance.vision/data/futures/um/daily/aggTrades/{s}/{key}"
    for tries in range(3):
        try:
            proof = request_archive(c, url, path)
            break
        except httpx.HTTPError:
            if tries == 2:
                raise
            time.sleep(2 * (tries + 1))
    quantity = np.zeros(2880)
    value = np.zeros(2880)
    columns = ["transact_time", "quantity", "price", "is_buyer_maker"]
    with ZipFile(path) as group, group.open(group.namelist()[0]) as data:
        for chunk in pd.read_csv(data, usecols=columns, chunksize=150000):
            assert chunk.is_buyer_maker.dtype == bool
            t = chunk.transact_time.to_numpy() // 60000 - timestamp(day) // 60
            assert t.min() >= 0 and t.max() < 1440
            side = (~chunk.is_buyer_maker).to_numpy().astype(np.int64)
            quantity += np.bincount(t * 2 + side, weights=chunk.quantity, minlength=2880)
            value += np.bincount(t * 2 + side, weights=chunk.quantity * chunk.price, minlength=2880)
    q, v = quantity.reshape(-1, 2), value.reshape(-1, 2)
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, checksum=proof, quantity=q, value=v)
    dest.with_suffix(".part").replace(dest)
    return proof, q, v


def main(year):
    rows = []
    times = []
    with (
        httpx.Client(proxy=os.environ.get("CHAINL_MARKET_PROXY"), trust_env=False, timeout=48.0) as c,
        TemporaryDirectory() as temp,
    ):
        for coin, when in SELECT[year]:
            day = when[:10]
            proof, q, v = extract(c, coin, day, Path(temp))
            market = month_table(when[:7]).markets[coin]
            idx = (timestamp(day) - market.opening) // 60
            qty = market.quantity[idx : idx + 1440]
            nominal = market.value[idx : idx + 1440]
            assert qty.shape == q.shape and nominal.shape == v.shape
            offset = (timestamp(when) - timestamp(day)) // 60
            for side in (0, 1):
                for tag, k in (("全天", slice(None)), ("决策分钟", slice(offset, offset + 1))):
                    direct = qty[k, side]
                    tape = q[k, side]
                    first = nominal[k, side].sum() / max(direct.sum(), 1.0e-12)
                    second = v[k, side].sum() / max(tape.sum(), 1.0e-12)
                    both = (direct > 0) & (tape > 0)
                    px0 = nominal[k, side][both] / direct[both]
                    px1 = v[k, side][both] / tape[both]
                    deviations = 1.0e4 * abs(px1 / px0 - 1.0)
                    rows.append(
                        [
                            coin,
                            when,
                            "买" if side else "卖",
                            tag,
                            len(direct),
                            int(both.sum()),
                            int((abs(direct - tape) <= np.maximum(1e-7, 1.0e-8 * direct)).sum()),
                            direct.sum(),
                            tape.sum(),
                            first,
                            second,
                            np.quantile(deviations, 0.95) if len(deviations) else None,
                            proof,
                        ]
                    )
                    for j in np.flatnonzero(abs(direct - tape) > np.maximum(1.0e-7, 1.0e-8 * direct)):
                        if tag == "全天":
                            times.append([coin, utc(timestamp(day) + int(j) * 60), side, direct[j], tape[j]])
            print(coin, day, len(times), flush=True)
    write_csv(
        OUT / f"trade-check-{year}.csv",
        [
            "合约",
            "取样",
            "方向",
            "区间",
            "分钟",
            "两者有成交",
            "数量相符",
            "分钟量",
            "逐笔量",
            "分钟均价",
            "逐笔均价",
            "分钟均价偏差95分位基点",
            "档案摘要",
        ],
        rows,
    )
    write_csv(OUT / f"trade-conflicts-{year}.csv", ["合约", "时间", "买方主动", "分钟量", "逐笔量"], times)
    frozen(
        OUT / f"trade-check-{year}.json",
        dict(
            archives=len(SELECT[year]),
            minutes=1440 * len(SELECT[year]),
            mismatch=len(times),
            source=digest(OUT / f"trade-check-{year}.csv"),
        ),
    )
    print(year, len(rows), len(times))


if __name__ == "__main__":
    main(int(sys.argv[1]))
