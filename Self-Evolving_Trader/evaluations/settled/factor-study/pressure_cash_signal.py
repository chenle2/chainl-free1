from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from sim.basket import utc
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from web import binance_spot
from pressure_supplement import ALIAS
from pressure_now import FINISH

SOURCE = Path("evaluations/live/pressure")
ROOT = Path("evaluations/live/pressure-extension")
START = 1798387200


def ticks(code, stamp, eligible):
    target = ALIAS.get(code, code)
    folder = ROOT / "observations" / str(stamp)
    f = folder / f"{code}.json"
    if f.exists():
        return f
    stop = stamp - 3600
    begin = stop - 168 * 3600
    if target not in eligible:
        frozen(
            f,
            dict(
                symbol=code,
                spot=target,
                available=False,
                begin=begin,
                end=stop,
                reason="不在可交易现货清单",
                timestamp=time.time_ns() // 1000000,
            ),
        )
        return f
    args = dict(symbol=target, startTime=1000 * begin, endTime=stop * 1000 - 1, interval="1h", limit=200)
    data = binance_spot._get("/api/v3/klines", args)
    full = len(data) == 168
    if full:
        full = all(
            r[0] == (begin + k * 3600) * 1000
            and r[6] == (begin + (k + 1) * 3600) * 1000 - 1
            and float(r[7]) > 0.0
            for k, r in enumerate(data)
        )
    ts = time.time_ns() // 1000000
    assert ts < stamp * 1000 and ts > stop * 1000
    if any(r[0] < begin * 1000 or r[6] >= stop * 1000 for r in data):
        raise ValueError("现货时点越界")
    frozen(
        f,
        dict(
            symbol=code,
            spot=target,
            available=full,
            begin=begin,
            end=stop,
            source=binance_spot._active_base,
            params=args,
            timestamp=ts,
            klines=data,
            reason=None if full else "整小时成交量不足",
        ),
    )
    return f


def check(stamp, raw):
    folder = ROOT / "observations" / str(stamp)
    meta = read(folder / "observed.json")
    assert meta["received"] < stamp * 1000 and meta["program"] == digest(Path(__file__))
    trace = read(SOURCE / "trial.json")
    assert trace["symbols"] == list(meta["items"])
    amount = np.full((168, len(meta["items"])), np.nan)
    for j, (k, ref) in enumerate(meta["items"].items()):
        f = folder / f"{k}.json"
        assert digest(f) == ref
        row = read(f)
        assert row["symbol"] == k and row["timestamp"] <= meta["received"] and row["end"] == stamp - 3600
        if not row["available"]:
            continue
        trade = row["klines"]
        assert len(trade) == 168
        price = np.asarray([float(v[4]) for v in trade]) * (1.0 if row["spot"] == k else 1000.0)
        cost = np.asarray([float(v[7]) for v in trade])
        ratio = np.log(price / raw[:, j])
        valid = (np.abs(ratio) <= 0.5) & (cost > 0.0)
        amount[valid, j] = cost[valid]
    return amount, meta


def observe(stamp):
    assert START <= stamp < FINISH and stamp - 3600 < time.time() < stamp
    place = ROOT / "observations" / str(stamp)
    signature = place / "observed.json"
    manifest = read(SOURCE / "trial.json")
    if not signature.exists():
        listing = binance_spot._get("/api/v3/exchangeInfo", {"showPermissionSets": "false"})
        active = {
            row["symbol"]
            for row in listing["symbols"]
            if row["status"] == "TRADING" and row["quoteAsset"] == "USDT"
        }
        assert "BTCUSDT" in active
        with ThreadPoolExecutor(max_workers=3) as pool:
            files = list(pool.map(lambda s: ticks(s, stamp, active), manifest["symbols"]))
        ready = time.time_ns() // 1000000
        assert ready < stamp * 1000
        registry = {p.stem: digest(p) for p in files}
        frozen(
            signature,
            dict(
                boundary=stamp,
                stop=stamp - 3600,
                items=registry,
                received=ready,
                program=digest(Path(__file__)),
                feed=digest(SOURCE / "trial.json"),
            ),
        )
    record = read(signature)
    dropped = []
    for name, value in record["items"].items():
        path = place / f"{name}.json"
        assert digest(path) == value
        if not read(path)["available"]:
            dropped.append(name)
    print(utc(stamp), len(record["items"]), dropped, digest(signature))


if __name__ == "__main__":
    observe(int(sys.argv[1]))
