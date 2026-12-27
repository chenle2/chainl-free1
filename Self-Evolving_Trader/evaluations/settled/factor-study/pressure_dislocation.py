from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile
from urllib.parse import quote
import os
import time
import csv
import io
import hashlib
import httpx
import numpy as np
from sim.basket import timestamp
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from pressure_inputs import load_data
from pressure_audit import HOME

KEY = "6e56e5b652acbeca3d1cd4c3d5bb58cc448a86451452079d11e9bcf0afb68cce"
PLAN = HOME / "event-34.json"
DIR = HOME / "event-34"
DAY = "2025-10-10"
START = timestamp(DAY)


def decode(pack):
    with ZipFile(io.BytesIO(pack)) as f:
        files = f.infolist()
        assert len(files) == 1 and files[0].file_size < 4000000
        rows = list(csv.reader(io.StringIO(f.read(files[0]).decode("utf-8-sig"))))
    if rows[0][0] == "open_time":
        rows = rows[1:]
    assert len(rows) == 1440
    series = np.asarray(
        [[int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), int(r[6])] for r in rows]
    )
    np.testing.assert_array_equal(series[:, 0], np.arange(1440) * 60000 + START * 1000)
    np.testing.assert_array_equal(series[:, 5] - series[:, 0], 59999.0)
    assert np.isfinite(series).all() and np.min(series[:, 1:5]) > 0.0
    return series[:, 1:5]


def fetch(client, symbol, field):
    stem = DIR / field / (symbol + ".zip")
    url = (
        "https://data.binance.vision/data/futures/um/daily/"
        + field
        + "/"
        + quote(symbol, safe="")
        + "/1m/"
        + quote(symbol, safe="")
        + "-1m-"
        + DAY
        + ".zip"
    )
    if not stem.exists():
        for i in range(4):
            try:
                r = client.get(url)
                if r.status_code == 404:
                    print("缺档", field, symbol, flush=True)
                    return field, symbol, None, None
                r.raise_for_status()
                expected = client.get(url + ".CHECKSUM").raise_for_status().text.split()[0]
                assert hashlib.sha256(r.content).hexdigest() == expected
                decode(r.content)
                stem.parent.mkdir(parents=True, exist_ok=True)
                stem.write_bytes(r.content)
                stem.with_suffix(".sha").write_text(expected)
                break
            except httpx.TransportError:
                if i == 3:
                    raise
                time.sleep(1 + i * 2)
            finally:
                time.sleep(0.3)
    assert digest(stem) == stem.with_suffix(".sha").read_text()
    return field, symbol, decode(stem.read_bytes()), digest(stem)


def main():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    data = load_data(2025, 0, True)
    batch = data.symbols[np.searchsorted(data.clock, START)].tolist()
    fields = ["markPriceKlines", "indexPriceKlines"]
    cases = [(s, m) for s in batch for m in fields]
    with (
        httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], trust_env=False, timeout=12.0) as client,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        records = list(pool.map(lambda p: fetch(client, *p), cases))
    book = {n: np.full((1440, 20, 4), np.nan) for n in fields}
    known = {}
    for field, name, frame, seal in records:
        if frame is None:
            continue
        book[field][:, batch.index(name)] = frame
        known[field + "/" + name + ".zip"] = seal
    output = DIR / "reference.npz"
    np.savez_compressed(output, symbols=batch, start=np.int64(START), **book)
    print("实际价格资料", len(known), len(records), digest(output))
    frozen(
        DIR / "market.json",
        dict(
            locked=KEY,
            source=digest(Path(__file__)),
            files=known,
            values=digest(output),
            missing=len(records) - len(known),
        ),
    )


if __name__ == "__main__":
    main()
