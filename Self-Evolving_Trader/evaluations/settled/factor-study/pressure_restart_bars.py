from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import os
import sys
import numpy as np
import httpx
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from pressure_forward_market import history, SIGNAL, NAMES, frame, request
from pressure_audit import HOME

SPEC = HOME / "verified-forward-106.json"
KEY = "b711d073dc6d5a10e1a7212bc8364138f8e39dcf89968452dbc603a21885ea2a"
RULE = read(SPEC)["design"]
BASE = RULE["起点"]
END = RULE["截止"]
ROOT = Path("evaluations/live/confirmed-rotation")
PREV = 1798405200


def span(t):
    assert BASE - 3600 <= t <= END and t % 3600 == 0
    return (PREV, t) if t == BASE - 3600 else (t - 3600, t)


def prices(t):
    start, stop = span(t)
    folder = ROOT / "bars" / str(t)
    proof = read(folder / "verified.json")
    data = folder / "minutes.npy"
    assert (
        proof["plan"] == KEY and proof["source"] == digest(Path(__file__)) and proof["tape"] == digest(data)
    )
    assert proof["through"] == t and proof["since"] == start and proof["assets"] == list(NAMES)
    x = np.load(data, allow_pickle=False)
    assert x.shape == ((stop - start) // 60, 20, 8) and proof["captured"] >= t * 1000
    return x


def window(t):
    assert BASE <= t < END
    prior = [history(h) for h in range(SIGNAL, PREV + 1, 3600)]
    extra = [prices(h) for h in range(BASE - 3600, t, 3600)]
    return np.concatenate([*prior, *extra], axis=0)[-10080:]


def collect(t):
    assert digest(SPEC) == KEY and time.time() >= t
    start, stop = span(t)
    folder = ROOT / "bars" / str(t)
    archive = folder / "verified.json"
    if not archive.exists():

        def fetch(code):
            f = folder / (code + ".json")
            if not f.exists():
                args = dict(
                    symbol=code,
                    interval="1m",
                    startTime=start * 1000,
                    endTime=stop * 1000 - 1,
                    limit=(stop - start) // 60,
                )
                rows = request(client, "/fapi/v1/klines", args)
                frame(rows, start, stop)
                frozen(f, dict(t=t, asset=code, rows=rows, received=time.time_ns() // 1000000))
            item = read(f)
            assert item["t"] == t and item["asset"] == code and item["received"] >= t * 1000
            return frame(item["rows"], start, stop), digest(f)

        with (
            httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], trust_env=False, timeout=16.0) as client,
            ThreadPoolExecutor(max_workers=3) as pool,
        ):
            done = list(pool.map(fetch, NAMES))
        tape = folder / "minutes.npy"
        np.save(tape, np.stack([a for a, _ in done], axis=1), allow_pickle=False)
        frozen(
            archive,
            dict(
                plan=KEY,
                source=digest(Path(__file__)),
                since=start,
                through=t,
                assets=list(NAMES),
                tape=digest(tape),
                raw=[b for _, b in done],
                captured=time.time_ns() // 1000000,
            ),
        )
    print("同期分钟", t, prices(t).shape, digest(archive))


if __name__ == "__main__":
    collect(int(sys.argv[1]))
