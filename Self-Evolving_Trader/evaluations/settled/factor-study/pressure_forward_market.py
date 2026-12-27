from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys
import time
import httpx
import numpy as np
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.basket import utc
from pressure_audit import HOME
from live_inputs import request

PLAN = HOME / "forward-53.json"
KEY = "010b01149ee7faa74b04efff86127039301523b2ed7d6084f5ad94cfb6dd4b92"
assert digest(PLAN) == KEY
CONFIG = read(PLAN)["design"]
FIRST = CONFIG["起点"]
END = CONFIG["截止"]
ROOT = Path("evaluations/live/shared-paper")
PRIMARY = Path("evaluations/live/pressure")
EXTRA = Path("evaluations/live/pressure-extension")
EARLIEST = FIRST - 169 * 3600
SIGNAL = FIRST - 3600
NAMES = tuple(read(PRIMARY / "trial.json")["symbols"])


def verify():
    assert all(digest(Path(p)) == h for p, h in read(PLAN)["inputs"].items())
    assert digest(PRIMARY / "trial.json") == CONFIG["观察组一"]
    assert digest(EXTRA / "trial.json") == CONFIG["观察组二"]
    assert len(set(NAMES)) == 20 and all(s.isalnum() for s in NAMES)


def frame(rows, a, b):
    ticks = np.arange(a, b, 60, dtype=np.int64)
    assert np.array_equal([int(k[0]) for k in rows], ticks * 1000)
    assert np.array_equal([int(k[6]) for k in rows], (ticks + 60) * 1000 - 1)
    raw = np.array([[float(k[j]) for j in (1, 2, 3, 4, 5, 7, 9, 10)] for k in rows])
    op, hi, lo, cl, vol, amount, buy, money = raw.T
    assert np.isfinite(raw).all() and np.min(lo) > 0.0
    assert np.all(hi >= np.maximum(op, cl)) and np.all(lo <= np.minimum(op, cl))
    bars = np.stack([op, hi, lo, cl, vol - buy, buy, amount - money, money], axis=1)
    assert np.min(bars[:, 4:]) >= -1.0e-7
    bars[:, 4:] = np.maximum(0.0, bars[:, 4:])
    for j in [4, 5]:
        known = bars[:, j] > 1.0e-9
        ratios = bars[known, j + 2] / bars[known, j]
        assert np.all(ratios >= lo[known] - 0.00002 * np.maximum(1.0, lo[known]))
        assert np.all(ratios <= hi[known] + 0.00002 * np.maximum(1.0, hi[known]))
    return bars


def query(client, symbol, begin, end):
    records = []
    proofs = []
    storage = ROOT / "raw" / str(begin) / symbol
    for a in range(begin, end, 480 * 60):
        b = min(end, a + 480 * 60)
        f = storage / f"{a}.json"
        if not f.exists():
            spec = dict(
                symbol=symbol, interval="1m", startTime=a * 1000, endTime=b * 1000 - 1, limit=(b - a) // 60
            )
            data = request(client, "/fapi/v1/klines", spec)
            ts = time.time_ns() // 1000000
            assert ts >= b * 1000
            frame(data, a, b)
            frozen(f, dict(asset=symbol, registered=KEY, from_second=a, end=b, ts=ts, rows=data))
            time.sleep(0.32)
        obj = read(f)
        assert obj["asset"] == symbol and obj["registered"] == KEY and obj["ts"] >= b * 1000
        assert obj["from_second"] == a and obj["end"] == b
        records.append(frame(obj["rows"], a, b))
        proofs.append([str(f.relative_to(ROOT)), digest(f), obj["ts"]])
    return symbol, np.vstack(records), proofs


def interval(t):
    assert t % 3600 == 0 and SIGNAL <= t <= END
    return (EARLIEST, t) if t == SIGNAL else (t - 3600, t)


def history(t):
    a, b = interval(t)
    path = ROOT / "tape" / str(t)
    audit = read(path / "receipt.json")
    assert audit["start"] == a and audit["end"] == b and audit["config"] == KEY
    assert audit["assets"] == list(NAMES) and audit["source"] == digest(Path(__file__))
    file = path / "minutes.npy"
    assert digest(file) == audit["tape"]
    array = np.load(file, allow_pickle=False)
    assert array.shape == ((b - a) // 60, 20, 8)
    return array


def capture(t, workers):
    verify()
    assert 1 <= workers <= 4 and time.time() > t
    a, b = interval(t)
    place = ROOT / "tape" / str(t)
    receipt = place / "receipt.json"
    if receipt.exists():
        print("已核实", utc(t), history(t).shape)
        return
    results = []
    proofs = []
    with (
        httpx.Client(
            proxy=os.environ["CHAINL_MARKET_PROXY"],
            timeout=18.0,
            trust_env=False,
            limits=httpx.Limits(max_connections=workers, max_keepalive_connections=workers),
        ) as client,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for seq, (symbol, array, lines) in enumerate(pool.map(lambda code: query(client, code, a, b), NAMES)):
            assert NAMES[seq] == symbol
            results.append(array)
            proofs.extend(lines)
            if t == SIGNAL:
                print(symbol, len(lines), len(array), flush=True)
    tape = np.stack(results, axis=1)
    assert tape.shape == ((b - a) // 60, 20, 8)
    ts = time.time_ns() // 1000000
    assert all(b * 1000 <= row[-1] <= ts for row in proofs)
    if b < END - 3600:
        assert ts < (b + 3600) * 1000
    place.mkdir(parents=True, exist_ok=True)
    file = place / "minutes.npy"
    with TemporaryDirectory(dir=place) as directory:
        x = Path(directory) / "minutes.npy"
        np.save(x, tape, allow_pickle=False)
        x.replace(file)
    frozen(
        receipt,
        dict(
            config=KEY,
            source=digest(Path(__file__)),
            start=a,
            end=b,
            issued=ts,
            tape=digest(file),
            assets=NAMES,
            inputs=proofs,
        ),
    )
    print("已核实", utc(t), history(t).shape, digest(receipt), flush=True)


if __name__ == "__main__":
    capture(int(sys.argv[1]), int(sys.argv[2]))
