from pathlib import Path
import os, httpx, sqlite3, hashlib
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from sim.basket import timestamp
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from minute_table import OUT, DATA
from microstructure.positioning import fetch
from iteration_study import LOC

D = DATA / "fresh-start"
A = OUT / "prospective"


def main():
    D.mkdir(exist_ok=True)
    A.mkdir(exist_ok=True)
    calendar = read(LOC / "synchronized/trial.json")["symbols"]
    pairs = [(s, timestamp("2026-12-25")) for s in calendar]
    path = D / "sample.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS readings(symbol TEXT,day INTEGER,digest TEXT,coverage INTEGER,samples BLOB,error TEXT,PRIMARY KEY(symbol,day))WITHOUT ROWID"
        )
        prior = set(db.execute("SELECT symbol,day FROM readings WHERE digest!=''"))
        with (
            httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], timeout=24.0, trust_env=False) as client,
            ThreadPoolExecutor(max_workers=2) as ex,
        ):
            for r in ex.map(lambda t: fetch(client, t), [v for v in pairs if v not in prior]):
                if r[2]:
                    with db:
                        db.execute("INSERT INTO readings VALUES(?,?,?,?,?,?)", r)
                else:
                    print("未取得", r[0], r[-1][:80], flush=True)
        rows = list(
            db.execute("SELECT symbol,day,digest,coverage FROM readings WHERE digest!='' ORDER BY symbol")
        )
        print(len(rows), sum(v[-1] for v in rows))
        assert len(rows) == len(calendar) == 20
        frozen(A / "opening-inputs.json", dict(rows=[list(v) for v in rows], sha256=digest(path)))
        print(digest(A / "opening-inputs.json"))


if __name__ == "__main__":
    main()
