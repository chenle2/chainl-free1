from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import httpx
import numpy as np
import pandas as pd

from sim.basket import timestamp, utc
from .watch import atomic_json


RECORD = np.dtype([("ms", "<i8"), ("px", "<f8"), ("qty", "<f8"), ("maker", "?")])


def location(root, start, symbol):
    return root / "trades" / str(start) / f"{symbol}.npz"


def request_archive(client, url, target):
    expected = client.get(url + ".CHECKSUM").raise_for_status().text.split()[0]
    digest = hashlib.sha256()
    with client.stream("GET", url) as response, target.open("wb") as out:
        response.raise_for_status()
        for block in response.iter_bytes(chunk_size=131072):
            digest.update(block)
            out.write(block)
    if digest.hexdigest() != expected:
        raise ValueError("成交档案与官方摘要不一致")
    return expected


def select_trades(path, start, stop, output):
    fields = ["price", "quantity", "transact_time", "is_buyer_maker"]
    total, previous = 0, -1
    with ZipFile(path) as archive, output.open("wb") as out:
        (name,) = archive.namelist()
        with archive.open(name) as stream, pd.read_csv(stream, usecols=fields, chunksize=25000) as chunks:
            for chunk in chunks:
                if chunk.transact_time.iloc[0] >= stop * 1000:
                    break
                sub = chunk[(chunk.transact_time >= start * 1000) & (chunk.transact_time < stop * 1000)]
                if sub.empty:
                    continue
                if (
                    sub.transact_time.iloc[0] < previous
                    or not sub.transact_time.is_monotonic_increasing
                    or sub.is_buyer_maker.dtype != bool
                ):
                    raise ValueError("交易时间或成交方向异常")
                if not (sub[["price", "quantity"]] > 0).all().all():
                    raise ValueError("交易价格或数量异常")
                block = np.empty(len(sub), dtype=RECORD)
                for key, column in zip(RECORD.names, ("transact_time", "price", "quantity", "is_buyer_maker")):
                    block[key] = sub[column]
                block.tofile(out)
                total += len(sub)
                previous = int(sub.transact_time.iloc[-1])
    if not total:
        raise ValueError("指定时段没有成交")
    return total


def read_trades(root, start, symbol):
    old = location(root, start, symbol)
    path = old.with_suffix(".bin")
    if not path.is_file():
        with np.load(old, allow_pickle=False) as data:
            return tuple(data[k] for k in RECORD.names)
    if not path.stat().st_size or path.stat().st_size % RECORD.itemsize:
        raise ValueError("成交数据长度无效")
    data = np.memmap(path, mode="r", dtype=RECORD)
    return tuple(data[k] for k in RECORD.names)


def cached_archive(client, url, path, folder):
    for candidate in path.parent.glob("tmp*/" + url.split("/")[-1]):
        if not candidate.is_file():
            continue
        digest = hashlib.sha256()
        with candidate.open("rb") as source:
            for block in iter(lambda: source.read(131072), b""):
                digest.update(block)
        if digest.hexdigest() == client.get(url + ".CHECKSUM").raise_for_status().text.split()[0]:
            return candidate, digest.hexdigest()
    archive = Path(folder) / url.split("/")[-1]
    return archive, request_archive(client, url, archive)


def export(client, root, symbol, start, hours):
    stop = start + hours * 3600
    day = utc(start)[:10]
    if utc(stop - 1)[:10] != day:
        raise ValueError("请按 UTC 天分别处理")
    path = location(root, start, symbol).with_suffix(".bin")
    path.parent.mkdir(parents=True, exist_ok=True)
    name = f"{symbol}-aggTrades-{day}.zip"
    url = f"https://data.binance.vision/data/futures/um/daily/aggTrades/{symbol}/{name}"
    with TemporaryDirectory(dir=path.parent) as folder:
        archive, digest = cached_archive(client, url, path, folder)
        output = Path(folder) / path.name
        rows = select_trades(archive, start, stop, output)
        output.replace(path)
    return dict(url=url, digest=digest, start=start, stop=stop, rows=rows)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, nargs="+", required=True)
    cli.add_argument("--hours", type=int, default=5)
    args = cli.parse_args()
    symbols = json.loads((args.state / "quotes.json").read_text())["fixed"]["perp"]
    log = args.state / "trades-manifest.json"
    done = json.loads(log.read_text()) if log.exists() else {}
    with httpx.Client(timeout=60, trust_env=False) as client:
        for start in args.start:
            for symbol in sorted(symbols):
                key = f"{start}-{symbol}"
                if (
                    any(
                        location(args.state, start, symbol).with_suffix(ext).is_file() for ext in (".bin", ".npz")
                    )
                    and key in done
                    and done[key]["stop"] == start + args.hours * 3600
                ):
                    continue
                if shutil.disk_usage(args.state).free < 2 * 1024**3:
                    raise OSError("存储空间不足")
                for i in range(3):
                    try:
                        done[key] = export(client, args.state, symbol, start, args.hours)
                        break
                    except (httpx.HTTPError, ValueError):
                        if i == 2:
                            raise
                        time.sleep(5 * (1 + i))
                atomic_json(log, done)
                print(key, len(done), done[key]["rows"], flush=True)


if __name__ == "__main__":
    main()
