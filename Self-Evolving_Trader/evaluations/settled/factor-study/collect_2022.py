from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sys
import time
import sqlite3
import zlib
import os
import httpx
from zipfile import BadZipFile
import numpy as np
from sim.basket import timestamp, utc, readonly
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from microstructure.positioning import jobs, decode
from microstructure.transactions import request_archive
from minute_store import active, address, key
from assemble import POOLS, ARCHIVE
from minute_table import OUT

HOME = OUT / "stress-2022"
PLAN = "d3c2d99c9403d9cf6134f01c464f0446128ce358d9b69db72e3ba3d62cd6aac2"
DB = HOME / "positioning.sqlite3"
DAY = 86400
START = timestamp("2022-01-01")
END = timestamp("2023-01-01")


def check():
    proof = OUT / "stress-2022.json"
    assert digest(proof) == PLAN and all(digest(OUT / k) == v for k, v in read(proof)["sources"].items())
    for y in (2021, 2022):
        pool = read(POOLS[y] / "pool.json")
        assert len(pool["cohorts"]) == 12
        for r in pool["cohorts"]:
            assert timestamp(r["source_end"]) < timestamp(r["asof"]) and len(set(r["symbols"][:20])) == 20
    HOME.mkdir(exist_ok=True, parents=True)


def artifact(client, file, url):
    marker = file.with_suffix(".json")
    if marker.exists():
        receipt = read(marker)
        assert (
            receipt["url"] == url
            and receipt["digest"] == digest(file)
            and receipt["bytes"] == file.stat().st_size
        )
        return receipt["digest"]
    temp = file.with_suffix(".part")
    for attempt in range(3):
        try:
            code = request_archive(client, url, temp)
            if file.exists():
                assert digest(file) == code
            else:
                temp.replace(file)
            frozen(marker, dict(url=url, digest=code, bytes=file.stat().st_size))
            return code
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in (403, 418, 429):
                raise
            if status == 404:
                return "404"
            if attempt == 2:
                return "http-" + str(status)
        except httpx.HTTPError as exc:
            if attempt == 2:
                return type(exc).__name__
        finally:
            time.sleep(0.35)
        time.sleep(3 * (attempt + 1))
    raise RuntimeError("公开行情读取异常")


def position(client, root, task):
    symbol, t = task
    assert symbol.isalnum() and symbol.endswith("USDT")
    name = symbol + "-metrics-" + utc(t)[:10] + ".zip"
    file = root / name
    code = artifact(
        client, file, f"https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{name}"
    )
    if len(code) != 64:
        return symbol, t, "", 0, b"", code
    try:
        values, count = decode(file.read_bytes(), symbol, t)
    except (BadZipFile, ValueError, KeyError) as error:
        return symbol, t, "", 0, b"", str(error)[:130]
    assert values.shape == (288, 6) and not np.isinf(values).any()
    return symbol, t, code, count, zlib.compress(values.tobytes(), 2), ""


def positions(client, pool, n, deadline):
    tasks = jobs([POOLS[2022]], START, END, 12, 20)
    assert len(tasks) == 8001 == len(set(tasks))
    root = HOME / "metrics"
    root.mkdir(exist_ok=True)
    frozen(
        HOME / "required.json",
        dict(
            plan=PLAN,
            tasks=[list(v) for v in tasks],
            pools={str(y): digest(POOLS[y] / "pool.json") for y in (2021, 2022)},
        ),
    )
    with closing(sqlite3.connect(DB)) as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute(
            "create table if not exists readings(symbol text,day integer,digest text,coverage integer,samples blob,error text,primary key(symbol,day))without rowid"
        )
        required = set(tasks)
        with closing(readonly(ARCHIVE)) as old:
            cached = old.execute(
                "select symbol,day,digest,coverage,samples,error from readings where day>=? and day<? and digest!=''",
                (START - 12 * DAY, END),
            ).fetchall()
        with con:
            con.executemany(
                "insert or ignore into readings values(?,?,?,?,?,?)", [r for r in cached if r[:2] in required]
            )
        already = set(con.execute("select symbol,day from readings where digest!='' or error='404'"))
        pending = [r for r in tasks if r not in already]
        print("持仓", len(tasks), len(already), len(pending), flush=True)
        consecutive = 0
        for i in range(0, len(pending), n * 10):
            if time.time() >= deadline:
                break
            rows = list(pool.map(lambda task: position(client, root, task), pending[i : i + n * 10]))
            with con:
                con.executemany("insert or replace into readings values(?,?,?,?,?,?)", rows)
            for r in rows:
                consecutive = consecutive + 1 if not r[2] else 0
                if consecutive >= 40:
                    raise ValueError(f"持仓连续缺失至 {r[0]} {utc(r[1])} {r[5]}")
            if i % 100 == 0:
                print(
                    "已处理",
                    i + len(rows),
                    utc(rows[-1][1]),
                    con.execute("select count(*) from readings where digest=''").fetchone()[0],
                    flush=True,
                )
        evidence = con.execute(
            "select symbol,day,digest,coverage,error from readings order by day,symbol"
        ).fetchall()
        problems = [r for r in evidence if not r[2]]
        print("登记", len(evidence), len(problems), problems[:4], flush=True)
        if len(evidence) == len(tasks) and all(r[4] == "404" for r in problems):
            assert {row[:2] for row in evidence} == required
            frozen(
                HOME / "position-evidence.json",
                dict(plan=PLAN, source=digest(Path(__file__)), rows=[list(v) for v in evidence]),
            )


def minutes(client, pool, n, deadline):
    tasks = list(active(2022))
    assert len(tasks) == 240 == len({key(r) for r in tasks})
    root = HOME / "minutes"
    root.mkdir(exist_ok=True)
    receipts = []
    failed = []

    def get(record):
        f = root / (key(record) + ".zip")
        sha = artifact(client, f, address(record))
        return [*record, sha, f.stat().st_size if f.exists() else 0]

    for i in range(0, len(tasks), n * 4):
        if time.time() >= deadline:
            break
        for r in pool.map(get, tasks[i : i + n * 4]):
            (receipts if len(r[3]) == 64 else failed).append(r)
        if i % 20 == 0:
            print("分钟", i, len(receipts), len(failed), flush=True)
    print("已取得", len(receipts), sum(r[4] for r in receipts), failed[:8], flush=True)
    if len(receipts) == len(tasks):
        frozen(HOME / "minute-evidence.json", dict(plan=PLAN, source=digest(Path(__file__)), rows=receipts))


def main(which, n, deadline, route):
    check()
    assert which in ("positions", "minutes") and n in (1, 2) and route in ("direct", "proxy")
    proxy = os.environ["CHAINL_MARKET_PROXY"] if route == "proxy" else None
    run = positions if which == "positions" else minutes
    with (
        httpx.Client(proxy=proxy, timeout=httpx.Timeout(75.0, connect=10.0), trust_env=False) as client,
        ThreadPoolExecutor(max_workers=n) as pool,
    ):
        run(client, pool, n, deadline)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
