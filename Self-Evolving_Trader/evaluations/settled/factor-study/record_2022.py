from __future__ import annotations
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile
import os
import time
import sys
import httpx
from sim.basket import timestamp, utc
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from collect_2022 import HOME, PLAN, POOLS, check, artifact, DAY

EVIDENCE = HOME / "trades"
FORMATS = ("trades", "aggTrades")
LUNA = ("LUNAUSDT", "2022-05-12")


def calendar():
    audit = read(HOME / "comparison.json")
    assert audit["plan"] == PLAN and audit["market"] == digest(POOLS[2022] / "panel.npz")
    assert all(digest(HOME / k) == v for k, v in audit["tables"].items())
    days = {d for d, s in audit["review"]}
    needed = {(s, d) for d, s in audit["review"]}
    for year in (2022, 2023):
        source = POOLS[year]
        pool = read(source / "pool.json")
        bars = read(source / "bars.json")
        for day in days:
            at = timestamp(day)
            for row in pool["cohorts"]:
                begin = timestamp(row["asof"])
                if row["asof"][:7] != day[:7] and not 0 < begin - at <= 40 * DAY:
                    continue
                for symbol in row["symbols"][:20]:
                    span = bars[symbol]
                    if span["start"] <= at <= span["end"] and at < pool["meta"][symbol]["delivery"]:
                        needed.add((symbol, day))
    assert LUNA in needed
    return sorted(needed, key=lambda pair: (pair != LUNA, pair[1], pair[0]))


def day_path(s, day, kind):
    assert (
        s.isalnum()
        and s.endswith("USDT")
        and kind in FORMATS
        and day[:4] == "2022"
        and utc(timestamp(day))[:10] == day
    )
    return EVIDENCE / f"{s}-{kind}-{day}.zip"


def url(s, day, kind):
    file = day_path(s, day, kind)
    return f"https://data.binance.vision/data/futures/um/daily/{kind}/{s}/{file.name}"


def first_record(file):
    with ZipFile(file) as z:
        infos = z.infolist()
        assert len(infos) == 1 and infos[0].filename.endswith(".csv") and infos[0].file_size < 4000000000
        with z.open(infos[0]) as f:
            row = f.readline(1024).decode("utf-8-sig").strip().split(",")
            if row[0].isdigit():
                return [], row
            return row, f.readline(1024).decode().strip().split(",")


def get(client, s, day, cutoff):
    result = []
    for kind in FORMATS:
        if time.time() >= cutoff:
            return None
        path = day_path(s, day, kind)
        code = artifact(client, path, url(s, day, kind))
        if len(code) != 64:
            print("缺失", s, day, kind, code, flush=True)
            return None
        fields, sample = first_record(path)
        i = 4 if kind == "trades" else 5
        assert (
            len(sample) >= i + 2 and timestamp(day) * 1000 <= int(sample[i]) < (timestamp(day) + DAY) * 1000
        )
        assert sample[i + 1].lower() in ("true", "false")
        result.append(dict(kind=kind, sha=code, size=path.stat().st_size, fields=fields, first=sample))
    return [s, day, *result]


def run(which, route, n, cutoff):
    check()
    EVIDENCE.mkdir(exist_ok=True)
    assert n in (1, 2) and route in ("proxy", "direct") and which in ("pilot", "full")
    cases = [LUNA, ("1000SHIBUSDT", "2022-05-28")] if which == "pilot" else calendar()
    if which == "full":
        frozen(
            HOME / "trades-plan.json",
            dict(
                plan=PLAN,
                source=digest(Path(__file__)),
                base=digest(HOME / "comparison.json"),
                pairs=[list(t) for t in cases],
            ),
        )
    print("待复核", len(cases), sorted(set(d for s, d in cases))[:20], flush=True)
    all_rows = []
    proxy = os.environ["CHAINL_MARKET_PROXY"] if route == "proxy" else None
    with (
        httpx.Client(timeout=httpx.Timeout(90.0, connect=12.0), trust_env=False, proxy=proxy) as client,
        ThreadPoolExecutor(max_workers=n) as pool,
    ):

        def collect(pair):
            return get(client, *pair, cutoff)

        for item in pool.map(collect, cases):
            if item is None:
                continue
            all_rows.append(item)
            if len(all_rows) % 5 == 0 or which == "pilot":
                print(
                    len(all_rows), item[0], item[1], [(m["size"], m["fields"]) for m in item[2:]], flush=True
                )
    print(
        "已取", len(all_rows), len(cases), sum(r["size"] for item in all_rows for r in item[2:]), flush=True
    )
    if which == "full" and len(all_rows) == len(cases):
        frozen(HOME / "trades-evidence.json", dict(plan=digest(HOME / "trades-plan.json"), records=all_rows))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
