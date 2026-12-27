from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import httpx
import numpy as np

from microstructure.watch import atomic_json
from sim.basket import timestamp, utc
from sim.rate_fit import month_edges


def required(markets, first, end, count, lookback):
    needed = set()
    for left, right in month_edges(first, end):
        pool = json.loads((markets[int(utc(left)[:4])] / "pool.json").read_text())
        record = next(entry for entry in pool["cohorts"] if timestamp(entry["asof"]) == left)
        names = record["symbols"][:count]
        if timestamp(record["source_end"]) >= left or len(set(names)) != count:
            raise ValueError("月初合约池不完整或使用未来信息")
        for name in names:
            if not re.fullmatch(r"[\w]+", name) or not name.endswith("USDT"):
                raise ValueError("合约名不合法")
            meta = pool["meta"][name]
            start = max(left - lookback * 86400, meta["launch"] // 86400 * 86400)
            for day in range(start, min(right, meta["delivery"]), 86400):
                date = datetime.fromtimestamp(day, timezone.utc)
                next_date = date.replace(day=1, month=1 + date.month % 12, year=date.year + (date.month == 12))
                key = utc(day)[:7] if next_date.timestamp() <= end else utc(day)[:10]
                needed.add((name, key))
    return sorted(needed, key=lambda row: (row[1], row[0]))


def decode(payload, period):
    values = []
    with ZipFile(io.BytesIO(payload)) as z:
        (filename,) = z.namelist()
        if z.getinfo(filename).file_size > 1024 * 1024:
            raise ValueError("小时档案体积异常")
        with z.open(filename) as file:
            for n, row in enumerate(csv.reader(io.TextIOWrapper(file, encoding="utf-8-sig"))):
                if n == 0 and row[0] == "open_time":
                    continue
                t = int(row[0])
                if t % 3600000 or int(row[6]) != t + 3599999 or not utc(t // 1000).startswith(period):
                    raise ValueError("指数小时档案时间与文件日期不一致")
                values.append([t // 1000, *map(float, row[1:5])])
    if not values:
        raise ValueError("指数档案没有记录")
    data = np.array(values)
    if not np.isfinite(data).all() or (np.diff(data[:, 0]) <= 0).any():
        raise ValueError("指数时刻重复或数值异常")
    prices = data[:, 1:]
    if (prices < 0).any() or (prices.min(axis=1) != data[:, 3]).any() or (prices.max(axis=1) != data[:, 2]).any():
        raise ValueError("指数高低点异常")
    return data


def fetch(client, root, item):
    symbol, period = item
    mode = "monthly" if len(period) == 7 else "daily"
    name = f"{symbol}-1h-{period}.zip"
    file = root / name
    digest_file = file.with_suffix(".sha256")
    address = f"https://data.binance.vision/data/futures/um/{mode}/indexPriceKlines/{symbol}/1h/{name}"
    for trial in range(4):
        try:
            cached = file.is_file() and digest_file.is_file()
            if cached:
                digest = digest_file.read_text().strip()
                raw = file.read_bytes()
            else:
                digest = client.get(address + ".CHECKSUM").raise_for_status().text.split()[0]
                raw = client.get(address).raise_for_status().content
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("指数档案摘要不符")
            data = decode(raw, period)
            if not cached:
                temp = file.with_suffix(".part")
                temp.write_bytes(raw)
                temp.replace(file)
                digest_file.write_text(digest)
                time.sleep(0.22)
            return dict(name=name, sha256=digest, hours=len(data), valid=int((data[:, 4] > 0).sum()), url=address)
        except (httpx.HTTPError, ValueError, BadZipFile, IndexError) as exc:
            code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else 0
            if code in (404, 403) or trial == 3 or file.exists():
                return dict(name=name, error=str(exc)[:180], url=address)
            wait = max(90, int(exc.response.headers.get("Retry-After", 90))) if code in (418, 429) else 2**trial
            time.sleep(wait)
    raise RuntimeError("指数档案下载失败")


def collect(input_roots, output, start, stop, workers):
    if stop > time.time() or stop % 86400 or not 1 <= workers <= 8:
        raise ValueError("行情日期或请求并发无效")
    tasks = required(input_roots, start, stop, 20, 8)
    output.mkdir(parents=True, exist_ok=True)
    print(len(tasks), "files", flush=True)
    answer = {}
    errors = 0
    proxy = os.environ.get("CHAINL_MARKET_PROXY")
    with httpx.Client(proxy=proxy, trust_env=False, timeout=30) as client, ThreadPoolExecutor(workers) as executor:
        for start_at in range(0, len(tasks), 48):
            batch = tasks[start_at:start_at+48]
            failures = 0
            for row in executor.map(lambda item: fetch(client, output, item), batch):
                answer[row["name"]] = row
                if "error" in row:
                    failures += 1
                    errors += 1
            atomic_json(output / "manifest.json", answer)
            print(len(answer), "hours", sum(v.get("hours", 0) for v in answer.values()), "errors", errors, flush=True)
            if failures >= 24:
                raise RuntimeError("指数档案请求连续失败")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=5)
    cli.add_argument("--start", default="2022-01-01", type=timestamp)
    cli.add_argument("--end", default="2026-12-25", type=timestamp)
    cli.add_argument("--output", type=Path, default=Path("evaluations/settled/factor-study/index"))
    cli.add_argument("--market", nargs=2, action="append", required=True)
    args = cli.parse_args()
    collect({int(y): Path(path) for y,path in args.market},args.output,args.start,args.end,args.workers)
