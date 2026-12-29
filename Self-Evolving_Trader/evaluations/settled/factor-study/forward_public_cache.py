from __future__ import annotations

import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import httpx
from forward_public_inputs import (
    HOUR,
    KEY,
    NAMES,
    ROOT,
    SPEC,
    VENUES,
    check,
    now,
    request,
)
from forward_public_signal import before

from microstructure.funding import read_rates
from microstructure.history import closed_rows
from sim.basket import readonly
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.regime_observation import digest


def snapshots(source, t, proxy):
    check(t)
    root = ROOT / str(t) / "cache"
    root.mkdir(exist_ok=True)
    require(root.resolve() != source.resolve(), "研究目录不能与行情库重合")
    proof = root / "receipt.json"
    if proof.exists():
        data = read(proof)
        require(data["plan"] == KEY and data["issued"] < t * 1000, "快照已过期")
        require(all(digest(root / f) == h for f, h in data["files"].items()), "行情快照变化")
        return root
    start = SPEC["前次"] - HOUR
    end = t - HOUR
    require(end * 1000 <= now() < t * 1000, "超出资料收集时间")
    quote = read(source / "quotes.json")
    frozen(root / "quotes.json", {k: quote[k] for k in ("rules", "fixed")})
    for name in ("bars-1h.sqlite3", "funding.sqlite3"):
        dest = root / name
        if not dest.is_file():
            with closing(readonly(source / name)) as original, closing(sqlite3.connect(dest)) as copy:
                original.backup(copy)

    def market(symbol):
        args = {"symbol": symbol, "startTime": start * 1000, "endTime": end * 1000 - 1, "limit": 100}
        candles = request(client, VENUES["perp"] + "/klines", {**args, "interval": "1h"})
        fees = request(client, VENUES["perp"] + "/fundingRate", args)
        bars = list(closed_rows(candles, HOUR, start, end))
        require([q[0] for q in bars] == list(range(start, end, HOUR)), "交易所返回的小时数据不完整")
        return symbol, bars, read_rates(fees, {symbol}, start * 1000, end * 1000)

    with (
        httpx.Client(timeout=8, proxy=proxy, trust_env=False) as client,
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        chunks = list(pool.map(market, NAMES))
    added = []
    revisions = []
    with (
        closing(sqlite3.connect(root / "bars-1h.sqlite3")) as db,
        closing(sqlite3.connect(root / "funding.sqlite3")) as funds,
    ):
        for name, candles, fees in chunks:
            for row in candles:
                value = ("binance", name, "1h", *row)
                saved = db.execute(
                    "select * from bars where source=? and symbol=? and interval=? and time=?", value[:4]
                ).fetchone()
                if saved:
                    if saved != value:
                        revisions.append([name, row[0]])
                else:
                    db.execute("insert into bars values(?,?,?,?,?,?,?,?,?,?,?,?)", value)
                    added.append([name, row[0]])
            funds.executemany("insert or ignore into payments values(?,?,?,?)", fees)
        db.commit()
        funds.commit()
        for conn in (db, funds):
            conn.execute("pragma wal_checkpoint(truncate)")
    issued = now()
    require(issued < t * 1000, "补齐资料时已超过截止时间")
    frozen(
        proof,
        {
            "paper": True,
            "plan": KEY,
            "script": digest(Path(__file__)),
            "issued": issued,
            "added": added,
            "retained": revisions,
            "begin": start,
            "end": end,
            "files": {
                name: digest(root / name) for name in ("quotes.json", "bars-1h.sqlite3", "funding.sqlite3")
            },
        },
    )
    print("隔离副本新增小时", len(added), "保留旧值", len(revisions), flush=True)
    return root


if __name__ == "__main__":
    source, t, proxy = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    cache = snapshots(source, t, proxy)
    before(cache, t, proxy)
