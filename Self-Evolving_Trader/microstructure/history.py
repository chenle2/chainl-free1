from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

from . import storage
from .watch import atomic_json, request

PERIODS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400}
SOURCES = {"spot": "binance_spot", "perp": "binance"}


def iso(seconds):
    return dt.datetime.fromtimestamp(seconds, dt.timezone.utc).isoformat()


def closed_rows(rows, period, since, until):
    last = since - period
    for row in rows:
        stamp = int(row[0]) // 1000
        end_ms = int(row[6]) + 1
        if stamp >= until:
            break
        if stamp < since or stamp <= last or stamp % period:
            raise ValueError(f"行情时间异常 {stamp}")
        if end_ms != (stamp + period) * 1000:
            logging.warning("排除不完整行情 %s", iso(stamp))
            continue
        o, h, low, c, vol = map(float, row[1:6])
        buy, count = float(row[9]), int(row[8])
        if (
            not all(math.isfinite(v) for v in (o, h, low, c, vol, buy))
            or count < 0
            or not 0 < low <= min(o, c) <= max(o, c) <= h
            or not 0 <= buy <= vol
        ):
            raise ValueError(f"行情数据异常 {stamp}")
        yield stamp, o, h, low, c, vol, buy, count, end_ms
        last = stamp


def page(market, symbol, interval, since, until):
    params = dict(symbol=symbol, interval=interval, startTime=since * 1000, endTime=until * 1000 - 1, limit=1000)
    rows = request(market, "klines", params)
    return list(closed_rows(rows, PERIODS[interval], since, until))


def update(market, symbol, interval, since, until):
    period = PERIODS[interval]
    total = 0
    while since < until:
        bars = page(market, symbol, interval, since, until)
        if not bars:
            break
        total += storage.save_bars(SOURCES[market], symbol, interval, bars)
        since = bars[-1][0] + period
        time.sleep(1.1)
    return total


def coverage(path, market, symbol, interval):
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='bars'").fetchone():
            return {}
        row = db.execute(
            """SELECT min(time),max(time),count(*),sum(tick_volume=0)
                         FROM bars WHERE source=? AND symbol=? AND interval=?""",
            (SOURCES[market], symbol, interval),
        ).fetchone()
    if not row[2]:
        return {}
    start, end, count, empty = row
    return dict(
        start=start, end=end, bars=count, missing=(end - start) // PERIODS[interval] + 1 - count, empty=empty
    )


def synchronize(path, market, symbol, interval, start, end):
    prior = coverage(path, market, symbol, interval)
    if not prior:
        update(market, symbol, interval, start, end)
    else:
        if prior["start"] > start:
            update(market, symbol, interval, start, min(end, prior["start"]))
        update(market, symbol, interval, max(start, prior["end"] + PERIODS[interval]), end)
    return coverage(path, market, symbol, interval)


def download(path, market, symbol, interval, start, end):
    error = ""
    for attempt in range(4):
        try:
            result = synchronize(path, market, symbol, interval, start, end)
            if not result or result["end"] < end - PERIODS[interval]:
                raise RuntimeError(f"{symbol} 行情尚未更新至 {iso(end)}")
            return result
        except Exception as exc:
            error = str(exc)
            logging.warning("历史行情请求失败 %s %s", symbol, error)
            if attempt < 3:
                time.sleep(60 if "429" in error or "限流" in error else 3 * (attempt + 1))
    return {"error": error}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--from-date", required=True, type=dt.date.fromisoformat)
    parser.add_argument("--until", type=dt.date.fromisoformat)
    parser.add_argument("--interval", choices=list(PERIODS), default="1h")
    parser.add_argument("--cohort", choices=("all", "spot", "crypto", "perp"), default="all")
    args = parser.parse_args()
    interval = args.interval
    period = PERIODS[interval]
    path = args.state / f"bars-{interval}.sqlite3"
    os.environ["TRADER_SNAPSHOT_DB"] = str(path)
    state = json.loads((args.state / "quotes.json").read_text())
    market = state.get("market", "spot")

    def midnight(day):
        return int(dt.datetime.combine(day, dt.time(), dt.timezone.utc).timestamp())

    start = midnight(args.from_date)
    now = int(request(market, "time", {})["serverTime"]) // 1000
    end = now // period * period
    if args.until:
        end = min(end, midnight(args.until))
    if end <= start:
        parser.error("数据日期范围无效")
    fixed = state["fixed"]
    targets = fixed[args.cohort] if args.cohort != "all" else sorted(set().union(*fixed.values()))
    progress = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(download, path, market, s, interval, start, end): s for s in targets}
        for job in as_completed(jobs):
            symbol = jobs[job]
            progress[symbol] = job.result()
            print(symbol, progress[symbol], flush=True)
            atomic_json(args.state / f"coverage-{interval}.json", progress)
    if any("error" in v for v in progress.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
