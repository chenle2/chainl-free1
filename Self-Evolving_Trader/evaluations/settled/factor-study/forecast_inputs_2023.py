from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import os, sqlite3, time, sys
import httpx

from microstructure.positioning import jobs, fetch
from sim.basket import timestamp, utc
from sim.regime_observation import digest
from assemble import ROOT, POOLS, ARCHIVE


from minute_table import OUT
from sim.group_ledger import frozen


def collect(deadline, workers):
    assert (
        digest(OUT / "check-2023.json") == "f2f6de9869be4a887bab4de23923060cadbc068cb07d87b00348feeb42c9264b"
    )
    home = OUT / "position-2023"
    home.mkdir(exist_ok=True)
    assert (
        digest(ROOT / "iteration/blended/plan.json")
        == "2b3b4e5917f93ff270f2fd82fd24813870f6ec08455880f730a3bc530659b102"
        and 1 <= workers <= 2
    )
    tasks = sorted(
        set(jobs([POOLS[2023]], timestamp("2023-01-01"), timestamp("2024-01-01"), 12, 20)),
        key=lambda k: (-k[1], k[0]),
    )
    frozen(
        home / "scope.json",
        dict(
            horizon=288,
            assets=len(tasks),
            pools=[digest(folder / "pool.json") for folder in [POOLS[2023]]],
        ),
    )
    first = home / "positioning.sqlite3"
    with closing(sqlite3.connect(first, timeout=30)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(
            "CREATE TABLE IF NOT EXISTS readings(symbol TEXT,day INTEGER,digest TEXT,coverage INTEGER,samples BLOB,error TEXT,PRIMARY KEY(symbol,day))WITHOUT ROWID"
        )
        with closing(sqlite3.connect(ARCHIVE.resolve().as_uri() + "?mode=ro", uri=True)) as old:
            available = old.execute(
                "SELECT symbol,day,digest,coverage,samples,error FROM readings WHERE day>=? AND day<? AND digest!=''",
                (timestamp("2022-12-20"), timestamp("2024-01-01")),
            ).fetchall()
            selected = set(tasks)
            with db:
                db.executemany(
                    "INSERT OR IGNORE INTO readings VALUES(?,?,?,?,?,?)",
                    [row for row in available if row[:2] in selected],
                )
        cache = set(
            db.execute("SELECT symbol,day FROM readings WHERE digest!='' OR error LIKE 'Client error%404%'")
        )
        todo = [job for job in tasks if job not in cache]
        print("required", len(tasks), "cached", len(cache), "pending", len(todo), flush=True)
        with (
            httpx.Client(proxy=os.environ.get("CHAINL_MARKET_PROXY"), timeout=24, trust_env=False) as client,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):

            def obtain(pair):
                if time.time() >= deadline:
                    return None
                return fetch(client, pair)

            errors = 0
            for pos in range(0, len(todo), workers * 5):
                if time.time() >= deadline:
                    break
                values = [x for x in pool.map(obtain, todo[pos : pos + workers * 5]) if x is not None]
                if not values:
                    break
                with db:
                    db.executemany("INSERT OR REPLACE INTO readings VALUES(?,?,?,?,?,?)", values)
                for symbol, stamp, source, _, _, error in values:
                    errors = errors + 1 if not source else 0
                    if errors >= 50:
                        raise ValueError(f"连续50份文档不可用 {utc(stamp)} {symbol} {error[:50]}")
                if pos % 100 == 0:
                    print(pos + len(values), utc(values[-1][1]), flush=True)
        current, bad = db.execute("SELECT COUNT(*),SUM(digest='') FROM readings").fetchone()
        print("end", len(tasks), current, bad or 0, len(tasks) - current)
        if current == len(tasks):
            items = db.execute(
                "select symbol,day,digest,coverage,error from readings order by day,symbol"
            ).fetchall()
            assert all(x[2] or "404" in str(x[4]) for x in items)
            assert {r[:2] for r in items} == set(tasks)
            frozen(home / "input-receipts.json", [list(r) for r in items])


if __name__ == "__main__":
    collect(int(sys.argv[1]), int(sys.argv[2]))
