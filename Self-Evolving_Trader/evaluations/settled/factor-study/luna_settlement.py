from pathlib import Path
from zipfile import ZipFile
import io
import time
import csv
import sys
import httpx
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import timestamp, utc
from sim.liquid_panel import load_universe
from collect_2022 import HOME, PLAN, check, artifact, POOLS

SYMBOL = "LUNAUSDT"
EVENT = timestamp("2022-05-12T15:30:00Z")
FOLDER = HOME / "settlement"
ANNOUNCEMENT = "https://www.binance.com/en/support/announcement/detail/ef3ce76d5c2d45ee9b6dc3f281cde744"
RULES = "https://www.binance.com/en/support/faq/detail/dd60dfbf654d4055aa6b217ea6d5ddba"


def collect(client, category, granularity):
    day = utc(EVENT)[:10]
    label = f"{SYMBOL}-{granularity}-{day}.zip"
    path = FOLDER / (category + "-" + label)
    url = f"https://data.binance.vision/data/futures/um/daily/{category}/{SYMBOL}/{granularity}/{label}"
    receipt = artifact(client, path, url)
    entry = dict(source=url, status=receipt[:8] if len(receipt) != 64 else "ok")
    if len(receipt) != 64:
        assert receipt == "404"
        return entry
    with ZipFile(path) as f:
        (name,) = f.namelist()
        with f.open(name) as stream:
            rows = [
                r
                for r in csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
                if r and r[0].isdecimal()
            ]
    rows = np.asarray(rows, dtype=float)
    grid = (rows[:, 0] // 1000).astype(int)
    values = rows[(grid >= EVENT - 1800) & (grid < EVENT)]
    unit = 60 if granularity == "1m" else 1
    if not len(values):
        entry.update(sha256=receipt, count=0, last=utc(int(grid[-1])))
        return entry
    assert np.array_equal(values[:, 0] / 1000, np.arange(EVENT - 1800, EVENT, unit))
    assert np.isfinite(values).all() and values[:, 1:5].min() > 0
    assert np.all(values[:, 2] >= values[:, 3])
    entry.update(
        sha256=receipt,
        count=len(values),
        reported=int(values[:, 8].sum()),
        minimum=float(values[:, 3].mean()),
        maximum=float(values[:, 2].mean()),
        mean_close=float(values[:, 4].mean()),
        last=float(values[-1, 4]),
        after=len(rows[grid >= EVENT]),
        reported_sizes=values[:, 8].astype(int).tolist(),
    )
    return entry


def run(route):
    check()
    FOLDER.mkdir(exist_ok=True)
    pool = read(POOLS[2022] / "pool.json")
    assert pool["meta"][SYMBOL]["delivery"] == EVENT
    data = load_universe(POOLS[2022], [SYMBOL], EVENT - 9000, EVENT + 9000)
    view = data.panel
    present = [
        [
            utc(int(t)),
            float(view.open[i, 0]),
            float(view.close[i, 0]),
            float(view.volume[i, 0]),
            bool(data.live[i, 0]),
        ]
        for i, t in enumerate(view.time)
    ]
    print(present)
    legs = {}
    with httpx.Client(
        timeout=30.0, trust_env=False, proxy=None if route == "direct" else "http://127.0.0.1:7890"
    ) as client:
        for category, period in (
            ("indexPriceKlines", "1m"),
            ("markPriceKlines", "1m"),
            ("klines", "1m"),
            ("indexPriceKlines", "1s"),
        ):
            record = collect(client, category, period)
            legs[category + "-" + period] = record
            print(
                category,
                period,
                record["status"],
                record.get("count"),
                record.get("reported"),
                record.get("minimum"),
                record.get("maximum"),
                record.get("mean_close"),
                record.get("last"),
                flush=True,
            )
            time.sleep(0.3)
    frozen(
        FOLDER / "record.json",
        dict(
            time=EVENT,
            scoped=PLAN,
            symbol=SYMBOL,
            policy=RULES,
            announcement=ANNOUNCEMENT,
            source=digest(Path(__file__)),
            archives=legs,
            panel=present,
        ),
    )


if __name__ == "__main__":
    run(sys.argv[1])
