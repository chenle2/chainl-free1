from __future__ import annotations
from collections import defaultdict
from contextlib import contextmanager
import pandas as pd
from zipfile import ZipFile
import csv, os, time, sys
from pathlib import Path
import httpx
import numpy as np
from check_minute_trades import extract
from minute_table import (
    month_table,
    POOLS,
    load_universe,
    DATA,
    OUT,
    read_minutes,
    digest,
    read,
    frozen,
    utc,
    timestamp,
    write_csv,
)
from microstructure.transactions import request_archive

EXAMINE = DATA / "comparison"


def collect(client, s, day, span):
    key = f"{s}-{span}-{day}.zip"
    assert s.isalnum() and span in {"1m", "1h"} and timestamp(day) % 86400 == 0
    url = f"https://data.binance.vision/data/futures/um/daily/klines/{s}/{span}/{key}"
    final = EXAMINE / key
    meta = final.with_suffix(".json")
    if final.exists() and meta.exists():
        proof = read(meta)
        assert proof["url"] == url and proof["sha"] == digest(final)
        return final, proof["sha"]
    temp = final.with_suffix(".part")
    for i in range(3):
        try:
            sha = request_archive(client, url, temp)
            break
        except httpx.HTTPError as e:
            if i == 2 or (isinstance(e, httpx.HTTPStatusError) and e.response.status_code in (403, 418, 429)):
                raise
            time.sleep(2 + i)
    temp.replace(final)
    frozen(meta, dict(url=url, sha=sha))
    time.sleep(0.2)
    return final, sha


def to_hourly(data, idx):
    bar = data.bars[idx : idx + 1440].reshape((24, 60, 4))
    q = data.quantity[idx : idx + 1440].reshape((24, 60, 2))
    return np.column_stack(
        [
            bar[:, 0, 0],
            bar[:, :, 1].max(1),
            bar[:, :, 2].min(1),
            bar[:, 59, 3],
            q.sum((1, 2)),
            q[:, :, 1].sum(1),
        ]
    )


def equal(x, y):
    return (abs(x - y) <= np.maximum(1e-7, 1e-8 * abs(y))).all(axis=-1)


def resolve(year):
    EXAMINE.mkdir(exist_ok=True)
    sample = defaultdict(set)
    with (OUT / f"gaps-{year}.csv").open(encoding="utf-8-sig") as f:
        for row in list(csv.reader(f))[1:]:
            sample[row[1][:10], row[2]].add(int(row[1][11:13]))
    assert 0 < len(sample) <= 200
    rows = []
    proofs = []
    with httpx.Client(
        timeout=httpx.Timeout(45.0, connect=10.0),
        proxy=os.environ.get("CHAINL_MARKET_PROXY"),
        trust_env=False,
    ) as client:
        for i, ((day, s), hours) in enumerate(
            sorted(sample.items(), key=lambda v: (v[0][1] != "BTCUSDT", v[0]))
        ):
            ref = timestamp(day)
            p = load_universe(POOLS[year], [s], ref, ref + 86400).panel
            hour = np.column_stack([v[:, 0] for v in (p.open, p.high, p.low, p.close, p.volume, p.buy)])
            orig = month_table(day[:7]).markets[s]
            base = to_hourly(orig, (ref - orig.opening) // 60)
            z, minute_sha = collect(client, s, day, "1m")
            m = read_minutes(z, ref, ref + 86400)
            minute = to_hourly(m, 0)
            z, hour_sha = collect(client, s, day, "1h")
            with ZipFile(z) as g, g.open(g.namelist()[0]) as src:
                h = pd.read_csv(src)
                assert np.array_equal(h.open_time.to_numpy(), np.arange(ref, ref + 86400, 3600) * 1000)
                daily = h[["open", "high", "low", "close", "volume", "taker_buy_volume"]].to_numpy(
                    dtype=float
                )
            is_test = s == "BTCUSDT" or (s == "ADAUSDT" and year == 2024)
            tape_sha = ""
            if is_test:
                tape_sha, q, v = extract(client, s, day, EXAMINE)
                tape = np.column_stack([q.reshape(-1, 60, 2).sum((1, 2)), q[:, 1].reshape(-1, 60).sum(1)])
            for k in range(24):
                if (
                    k not in hours
                    and equal(hour[k], base[k])
                    and equal(daily[k], hour[k])
                    and equal(minute[k], base[k])
                ):
                    continue
                rows.append(
                    [
                        utc(ref + k * 3600),
                        s,
                        int(k in hours),
                        int(equal(hour[k], base[k])),
                        int(equal(daily[k], hour[k])),
                        int(equal(daily[k], minute[k])),
                        int(equal(base[k], minute[k])),
                        int(equal(daily[k], base[k])),
                        *(list(tape[k]) if is_test else ["", ""]),
                        *hour[k],
                        *base[k],
                        *daily[k],
                        *minute[k],
                    ]
                )
            proofs.append([day, s, minute_sha, hour_sha, tape_sha])
            print(i, day, s, len(rows), flush=True)
            write_csv(
                OUT / f"compare-{year}.csv",
                [
                    "时间",
                    "合约",
                    "原差异",
                    "小时等月分钟",
                    "日小时等小时",
                    "日小时等日分钟",
                    "月分钟等日分钟",
                    "日小时等月分钟",
                    "逐笔量",
                    "逐笔买量",
                    *(
                        p + k
                        for p in ["原小时", "月分钟", "日小时", "日分钟"]
                        for k in ["开", "高", "低", "收", "数量", "买量"]
                    ),
                ],
                rows,
            )
            write_csv(
                OUT / f"compare-sources-{year}.csv", ["日期", "合约", "日分钟", "日小时", "聚合成交"], proofs
            )
    frozen(
        OUT / f"compare-{year}.json",
        dict(
            source=digest(OUT / f"gaps-{year}.csv"),
            evidence=digest(OUT / f"compare-sources-{year}.csv"),
            result=digest(OUT / f"compare-{year}.csv"),
            files=len(sample),
        ),
    )


if __name__ == "__main__":
    resolve(int(sys.argv[1]))
