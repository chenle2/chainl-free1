from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date, datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
import time

import httpx

from .history import PERIODS
from .replay import import_klines
from .watch import atomic_json

URL = "https://data.binance.vision/data/futures/um/monthly/klines"


def month_days(first):
    return date(first.year + int(first.month == 12), first.month % 12 + 1, 1)


def stamp(day):
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp())


def count(db, symbol, interval, first, stop):
    if not db.is_file():
        return 0
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        return conn.execute(
            """SELECT count(*) FROM bars WHERE source='binance'
                              AND symbol=? AND interval=? AND time>=? AND time<?""",
            (symbol, interval, stamp(first), stamp(stop)),
        ).fetchone()[0]


def fetch(client, symbol, interval, day):
    filename = f"{symbol}-{interval}-{day:%Y-%m}.zip"
    url = f"{URL}/{symbol}/{interval}/{filename}"
    digest = client.get(url + ".CHECKSUM").raise_for_status().text.split()[0]
    payload = client.get(url).raise_for_status().content
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"{filename} 摘要不匹配")
    with TemporaryDirectory() as temp:
        saved = Path(temp) / filename
        saved.write_bytes(payload)
        loaded = import_klines(saved, "binance", symbol, interval)
    return dict(url=url, sha256=digest, bars=loaded)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--start", type=date.fromisoformat, required=True)
    cli.add_argument("--end", type=date.fromisoformat, required=True)
    cli.add_argument("--interval", choices=["1m", "5m", "15m", "1h"], default="1m")
    args = cli.parse_args()
    if (
        args.start.day != 1
        or args.end.day != 1
        or args.start >= args.end
        or args.end > datetime.now(timezone.utc).date()
    ):
        cli.error("使用已经结束的完整 UTC 月份")
    root = args.state
    db = root / f"bars-{args.interval}.sqlite3"
    os.environ["TRADER_SNAPSHOT_DB"] = str(db)
    symbols = json.loads((root / "quotes.json").read_text())["fixed"]["perp"]
    log = root / f"archive-{args.interval}.json"
    manifest = json.loads(log.read_text()) if log.exists() else {}
    day = args.start
    failures = []
    with httpx.Client(timeout=30, trust_env=False) as client:
        while day < args.end:
            stop = month_days(day)
            expected = (stamp(stop) - stamp(day)) // PERIODS[args.interval]
            for symbol in symbols:
                key = f"{day:%Y-%m}-{symbol}"
                if key in manifest and count(db, symbol, args.interval, day, stop) == expected:
                    continue
                if shutil.disk_usage(root).free < 2 * 1024**3:
                    raise OSError("剩余空间低于 2 GiB，保留已完成月份")
                for attempt in range(3):
                    try:
                        result = fetch(client, symbol, args.interval, day)
                        if count(db, symbol, args.interval, day, stop) != expected:
                            raise ValueError(f"{key} 数据不完整")
                        manifest[key] = result
                        atomic_json(log, manifest)
                        break
                    except Exception as exc:
                        logging.warning("%s 暂未导入 %s", key, exc)
                        if attempt == 2:
                            failures.append(key)
                        else:
                            time.sleep(5 + 10 * attempt)
                time.sleep(0.25)
            print(day, len(manifest), failures, flush=True)
            day = stop
    if failures:
        raise RuntimeError(f"以下行情未导入 {failures}")


if __name__ == "__main__":
    main()
