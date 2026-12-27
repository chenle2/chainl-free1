from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import time

from .watch import atomic_json, listing
from .funding import refresh
from .history import update
from sim.basket import load_panel, timestamp


def copy_rows(source, dest, table, names, column, begin):
    with closing(sqlite3.connect(dest, timeout=15)) as db:
        db.execute("ATTACH DATABASE ? AS seed", (source.resolve().as_uri() + "?mode=ro",))
        for name in names:
            with db:
                db.execute(
                    f"INSERT OR IGNORE INTO {table} SELECT * FROM seed.{table} WHERE symbol=? AND {column}>=?",
                    (name, begin),
                )
        db.execute("DETACH DATABASE seed")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--pool", type=Path, required=True)
    cli.add_argument("--rank-day", required=True)
    cli.add_argument("--count", type=int, required=True)
    args = cli.parse_args()
    ranks = json.loads((args.pool / "pool.json").read_text())["cohorts"]
    row = next(v for v in ranks if timestamp(v["asof"]) == timestamp(args.rank_day))
    symbols = row["symbols"][: args.count]
    if len(set(symbols)) != args.count:
        cli.error("市场数量不足")
    live = listing("perp")
    if not set(symbols).issubset(live):
        raise RuntimeError("部分合约已停止交易")
    spec = json.loads((args.state / "quotes.json").read_text())
    names = sorted(set(symbols) - set(spec["fixed"]["perp"]))
    atomic_json(args.state / "additional.json", names)
    cutoff = timestamp(args.rank_day) - 40 * 86400
    bars = args.state / "bars-1h.sqlite3"
    os.environ["TRADER_SNAPSHOT_DB"] = str(bars)
    copy_rows(args.pool / "bars-1h.sqlite3", bars, "bars", names, "time", cutoff)
    dest = args.state / "funding.sqlite3"
    copy_rows(args.pool / "funding.sqlite3", dest, "payments", names, "ms", cutoff * 1000)
    now = int(time.time())
    end = now // 3600 * 3600
    with closing(sqlite3.connect(bars, timeout=15)) as db:
        cursors = dict(
            db.execute(
                "SELECT symbol,max(time) FROM bars WHERE source='binance' AND interval='1h' GROUP BY symbol"
            )
        )
    for s in names:
        update("perp", s, "1h", cursors[s] + 3600, end)
        time.sleep(0.25)
    with closing(sqlite3.connect(dest, timeout=15)) as db:
        refresh(db, names, cutoff * 1000, now * 1000)
    panel = load_panel(args.state, "1h", cutoff, end, universe=symbols, rules=live)
    print("online", datetime.now(timezone.utc), panel.close.shape, names, flush=True)


if __name__ == "__main__":
    main()
