from __future__ import annotations

import argparse
import os
import csv
from io import TextIOWrapper
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import httpx
import numpy as np

from sim.basket import timestamp, utc
from microstructure.transactions import request_archive
from microstructure.watch import atomic_json


def validate(bars, first):
    expected = np.arange(first, first + 86400, 60)
    if bars.shape != (1440, 6) or not np.array_equal(bars[:, 0], expected):
        raise ValueError("标记价格时段偏移或缺失")
    prices = bars[:, 1:5]
    if not np.isfinite(prices).all() or np.min(prices) <= 0:
        raise ValueError("标记价格无效")
    if not np.array_equal(prices.max(axis=1), bars[:, 2]) or not np.array_equal(
        prices.min(axis=1), bars[:, 3]
    ):
        raise ValueError("标记价格高低点与开收盘价不一致")


def decode(path, first):
    with ZipFile(path) as source:
        files = [p for p in source.namelist() if p.endswith(".csv")]
        if len(files) != 1:
            raise ValueError("标记价格压缩包内的文件数量无效")
        with source.open(files[0]) as stream:
            data = csv.reader(TextIOWrapper(stream, encoding="utf-8-sig"))
            rows = [r[:6] for i, r in enumerate(data) if i or r[0].isdigit()]
    bars = np.asarray(rows, dtype=float)
    if bars.shape != (1440, 6):
        raise ValueError("标记价格数据格式错误")
    bars[:, 0] /= 1000
    validate(bars, first)
    return bars


def fetch(client, path, url, stamp):
    for trial in range(4):
        try:
            digest = request_archive(client, url, path)
            return digest, decode(path, stamp)
        except (httpx.HTTPError, ValueError) as exc:
            code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else 0
            if trial == 3 or code in (403, 404):
                raise
            delay = max(90, int(exc.response.headers.get("Retry-After", 90))) if code in (429, 418) else 4
            time.sleep(delay * (trial + 1))
    raise RuntimeError("获取标记价格失败")


def collect(market, output, dates, size):
    output.mkdir(exist_ok=True, parents=True)
    manifest = output / "manifest.json"
    seen = json.loads(manifest.read_text()) if manifest.is_file() else {}
    with httpx.Client(timeout=35, trust_env=False, proxy=os.environ.get("CHAINL_MARKET_PROXY")) as client, TemporaryDirectory() as temp:
        for stamp in dates:
            date = utc(stamp)[:10]
            if stamp % 86400 or stamp + 86400 > time.time():
                raise ValueError("需要完整 UTC 自然日")
            source = market[int(date[:4])]
            pool = json.loads((source / "pool.json").read_text())
            asof = timestamp(date[:7] + "-01")
            cohort = next(row for row in pool["cohorts"] if timestamp(row["asof"]) == asof)
            symbols = cohort["symbols"][:size]
            if len(set(symbols)) != size or timestamp(cohort["source_end"]) >= asof:
                raise ValueError("排名或生效时间有误")
            for symbol in symbols:
                if not symbol.isalnum():
                    raise ValueError("合约名称无效")
                name = f"{date}-{symbol}-markPriceKlines"
                target = output / (name + ".npz")
                url = f"https://data.binance.vision/data/futures/um/daily/markPriceKlines/{symbol}/1m/{symbol}-1m-{date}.zip"
                if target.exists() and name in seen and seen[name]["url"] == url:
                    with np.load(target, allow_pickle=False) as existing:
                        validate(existing["bars"], stamp)
                    continue
                digest, bars = fetch(client, Path(temp) / "mark.zip", url, stamp)
                part = target.with_suffix(".tmp")
                with part.open("wb") as stream:
                    np.savez_compressed(stream, bars=bars)
                part.replace(target)
                seen[name] = dict(sha256=digest, rows=len(bars), url=url, start=stamp, end=stamp + 86340)
                atomic_json(manifest, seen)
                time.sleep(0.35)
            print(date, len(symbols), len(seen), flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--market", nargs=2, action="append", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--dates", type=timestamp, nargs="+", required=True)
    cli.add_argument("--size", type=int, default=20)
    args = cli.parse_args()
    collect({int(y): Path(p) for y, p in args.market}, args.output, args.dates, args.size)


if __name__ == "__main__":
    main()
