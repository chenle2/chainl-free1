from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date, datetime, time as daytime, timezone
import json
import logging
import math
from pathlib import Path
import sqlite3
import time

from .watch import request


def read_rates(rows, symbols, start_ms, stop_ms):
    result = []
    for row in rows:
        symbol, stamp = row["symbol"], int(row["fundingTime"])
        if symbol not in symbols or not start_ms <= stamp < stop_ms:
            continue
        rate = float(row["fundingRate"])
        price = float(row.get("markPrice") or 0)
        if not math.isfinite(rate) or not 0 <= price < math.inf:
            raise ValueError(symbol)
        result.append((symbol, stamp, rate, price))
    return result


def connect(root):
    db = sqlite3.connect(root / "funding.sqlite3", timeout=10)
    db.execute("""CREATE TABLE IF NOT EXISTS payments(
      symbol TEXT, ms INTEGER, rate REAL NOT NULL, mark REAL NOT NULL,
      PRIMARY KEY(symbol,ms)) WITHOUT ROWID""")
    return db


def refresh(db, symbols, start_ms, stop_ms):
    for symbol in symbols:
        last = db.execute("SELECT MAX(ms) FROM payments WHERE symbol=?", (symbol,)).fetchone()[0]
        lower = max(start_ms, last + 1) if last else start_ms
        while lower < stop_ms:
            response = request(
                "perp", "fundingRate", dict(symbol=symbol, startTime=lower, endTime=stop_ms - 1, limit=1000)
            )
            rows = read_rates(response, {symbol}, lower, stop_ms)
            if not rows:
                break
            with db:
                db.executemany("INSERT OR REPLACE INTO payments VALUES(?,?,?,?)", rows)
            lower = max(row[1] for row in rows) + 1
            if len(response) < 1000:
                break
            time.sleep(0.75)
        print(
            symbol,
            db.execute("SELECT count(*), min(ms), max(ms) FROM payments WHERE symbol=?", (symbol,)).fetchone(),
            flush=True,
        )
        time.sleep(0.65)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--from-date", type=date.fromisoformat, required=True)
    args = cli.parse_args()
    start = int(datetime.combine(args.from_date, daytime(), timezone.utc).timestamp()) * 1000
    symbols = json.loads((args.state / "quotes.json").read_text())["fixed"]["perp"]
    with closing(connect(args.state)) as db:
        for index in range(3):
            try:
                refresh(db, symbols, start, time.time_ns() // 1000000)
                return
            except Exception:
                if index == 2:
                    raise
                logging.exception("资金费数据暂不可用")
                time.sleep(62)


if __name__ == "__main__":
    main()
