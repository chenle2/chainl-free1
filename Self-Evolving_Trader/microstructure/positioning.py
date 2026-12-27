from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import sqlite3
import time
from zipfile import ZipFile
import zlib

import httpx
import numpy as np

from sim.basket import timestamp, utc


FIELDS = (
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
)


def jobs(roots, start, end, days, count):
    pending = set()
    for root in roots:
        pool = json.loads((root / "pool.json").read_text())
        cohorts = pool["cohorts"]
        for i, row in enumerate(cohorts):
            t = timestamp(row["asof"])
            if not start <= t < end:
                continue
            date = datetime.fromtimestamp(t, timezone.utc)
            limit = int(
                date.replace(
                    year=date.year + int(date.month == 12), month=date.month % 12 + 1, day=1
                ).timestamp()
            )
            next_time = timestamp(cohorts[i + 1]["asof"]) if i + 1 < len(cohorts) else limit
            next_time = min(limit, next_time)
            if t % 86400 or timestamp(row["source_end"]) >= t or len(row["symbols"]) < count:
                raise ValueError("排名时间或合约数量有误")
            for s in row["symbols"][:count]:
                until = min(next_time, end, pool["meta"][s]["delivery"])
                pending.update((s, d) for d in range(t - days * 86400, until, 86400))
    return sorted(pending, key=lambda pair: (-pair[1], pair[0]))


def decode(payload, symbol, day):
    values = np.full((288, len(FIELDS)), np.nan, dtype="<f4")
    seen = set()
    with ZipFile(io.BytesIO(payload)) as z:
        (name,) = z.namelist()
        if z.getinfo(name).file_size > 2_000_000:
            raise ValueError("日档案体积异常")
        with z.open(name) as stream, io.TextIOWrapper(stream, encoding="utf-8-sig") as raw:
            for row in csv.DictReader(raw):
                stamp = int(datetime.fromisoformat(row["create_time"]).replace(tzinfo=timezone.utc).timestamp())
                if row["symbol"] != symbol or not day <= stamp < day + 86400 or stamp % 300 > 2:
                    raise ValueError(f"{symbol} 日期或时间错误 {row['create_time']}")
                index = (stamp - day) // 300
                data = [float(row[k]) if row[k] not in ("", "NaN", "null") else math.nan for k in FIELDS]
                block = np.asarray(data, dtype="<f4")
                block[~np.isfinite(block) | (block <= 0)] = np.nan
                if index in seen and not np.array_equal(block, values[index], equal_nan=True):
                    raise ValueError("同一数据点出现冲突")
                values[index] = block
                seen.add(index)
    if not seen:
        raise ValueError("持仓数据为空")
    return values, len(seen)


def fetch(client, job):
    symbol, day = job
    if not symbol.isalnum():
        raise ValueError("合约名称不符合要求")
    date = utc(day)[:10]
    uri = f"https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{date}.zip"
    for i in range(4):
        try:
            expected = client.get(uri + ".CHECKSUM").raise_for_status().text.split()[0]
            data = client.get(uri).raise_for_status().content
            digest = hashlib.sha256(data).hexdigest()
            if digest != expected:
                raise ValueError("持仓数据摘要不一致")
            readings, samples = decode(data, symbol, day)
            return symbol, day, digest, samples, zlib.compress(readings.tobytes(), level=2), ""
        except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
            code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else 0
            error = str(exc)[:140]
            if code in (404, 403) or i == 3:
                return symbol, day, "", 0, b"", error
            delay = 5 * (i + 1)
            if code in (429, 418):
                delay = max(90, int(exc.response.headers.get("Retry-After", 90)))
            time.sleep(delay)
        finally:
            time.sleep(0.35)


def retrieve(root, pending, workers):
    root.mkdir(exist_ok=True, parents=True)
    path = root / "positioning.sqlite3"
    with closing(sqlite3.connect(path, timeout=20)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("""CREATE TABLE IF NOT EXISTS readings(
               symbol TEXT,day INTEGER,digest TEXT,coverage INTEGER,samples BLOB,error TEXT,
               PRIMARY KEY (symbol,day)) WITHOUT ROWID""")
        known = set(db.execute("SELECT symbol,day FROM readings WHERE digest!=''"))
        tasks = [entry for entry in pending if entry not in known]
        print("archives", len(pending), "cached", len(pending) - len(tasks), "required", len(tasks), flush=True)
        failed = 0
        consecutive = 0
        start = time.monotonic()
        with (
            httpx.Client(limits=httpx.Limits(max_connections=workers), timeout=25, trust_env=False) as client,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            for k in range(0, len(tasks), workers * 10):
                batch = tasks[k : k + workers * 10]
                data = list(pool.map(lambda row: fetch(client, row), batch))
                with db:
                    db.executemany("INSERT OR REPLACE INTO readings VALUES(?,?,?,?,?,?)", data)
                for symbol, day, _, _, _, error in data:
                    if not error:
                        consecutive = 0
                        continue
                    consecutive += 1
                    failed += 1
                    if failed <= 10 or failed % 100 == 0:
                        print(symbol, utc(day), error[:95], flush=True)
                    if consecutive >= 50:
                        raise RuntimeError("连续 50 份档案缺失，暂停导入以便检查")
                finished = k + len(data)
                if k == 0 or finished // 100 != k // 100 or finished == len(tasks):
                    print(
                        "progress",
                        finished,
                        len(tasks),
                        utc(data[-1][1])[:10],
                        "failed",
                        failed,
                        "seconds",
                        round(time.monotonic() - start),
                        flush=True,
                    )
        print("complete", len(tasks) - failed, "missing", failed, flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--markets", type=Path, nargs="+", required=True)
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--days", type=int, default=8)
    cli.add_argument("--count", type=int, default=20)
    cli.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = cli.parse_args()
    if args.start >= args.end or args.end > time.time() or args.days < 0:
        cli.error("要求已结束的完整时段")
    retrieve(args.state, jobs(args.markets, args.start, args.end, args.days, args.count), args.workers)


if __name__ == "__main__":
    main()
