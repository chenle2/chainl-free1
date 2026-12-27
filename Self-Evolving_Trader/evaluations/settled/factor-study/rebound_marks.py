from pathlib import Path
from tempfile import TemporaryDirectory
import os
import csv
import httpx
import numpy as np
from microstructure.mark_prices import fetch, validate
from sim.group_ledger import frozen, read
from sim.basket import utc, timestamp
from sim.regime_observation import digest
from assemble import ROOT

D = ROOT / "iteration/rebound/diagnosis"
E = ROOT / "iteration/weekday/cases"
ref = ROOT.parent / "minute-risk"


def read_rows(source):
    with source.open(encoding="utf-8-sig") as fp:
        return list(csv.reader(fp))[1:]


def prices(symbol, day):
    tag = utc(day)[:10]
    if symbol == "EVAAUSDT":
        source = E / ("mark-" + tag + ".json")
        item = read(source)
        raw = np.array(item["prices"])
        validate(raw, day)
        return raw, item["source"]
    known = ref / f"{tag}-{symbol}-markPriceKlines.npz"
    if known.exists():
        with np.load(known, allow_pickle=False) as data:
            raw = data["bars"]
        validate(raw, day)
        return raw, digest(known)
    dest = D / (symbol + "-" + tag + ".json")
    if not dest.exists():
        url = f"https://data.binance.vision/data/futures/um/daily/markPriceKlines/{symbol}/1m/{symbol}-1m-{tag}.zip"
        with (
            TemporaryDirectory() as tmp,
            httpx.Client(proxy=os.environ.get("CHAINL_MARKET_PROXY"), trust_env=False, timeout=25) as c,
        ):
            proof, raw = fetch(c, Path(tmp) / "marks.zip", url, day)
        frozen(dest, dict(source=proof, url=url, bars=raw.tolist()))
    record = read(dest)
    raw = np.array(record["bars"])
    validate(raw, day)
    return raw, record["source"]


def main():
    results = {}
    for symbol, stamp in (("EVAAUSDT", "2026-12-11T00:00:00Z"), ("LABUSDT", "2026-07-07T22:00:00Z")):
        first = timestamp(stamp)
        last = first + 6 * 3600
        (entry,) = [item for item in read_rows(D / "predictions.csv") if item[:2] == [stamp, symbol]]
        source = [prices(symbol, t) for t in range(first - first % 86400, last, 86400)]
        tape = np.concatenate([r[0] for r in source])
        sample = tape[(tape[:, 0] >= first) & (tape[:, 0] < last)]
        assert np.array_equal(sample[:, 0], np.arange(first, last, 60))
        gross = sample[-1, 4] / sample[0, 1] - 1
        results[symbol] = dict(
            start=stamp,
            source=[r[1] for r in source],
            count=len(sample),
            observed=float(entry[-1]),
            marks=float(gross),
            difference=float(gross - float(entry[-1])),
            open=sample[0, 1],
            close=sample[-1, 4],
            highest=sample[:, 2].max(),
            lowest=sample[:, 3].min(),
        )
        print(symbol, len(sample), entry[-1], gross)
    frozen(D / "mark-check.json", results)


if __name__ == "__main__":
    main()
