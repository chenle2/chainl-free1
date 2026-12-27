from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import math
import os
import time

import httpx

from sim.basket import readonly, utc
from sim.group_ledger import read, frozen
from sim.paper import funding_rates


def open_prices(client, symbol, first, stop):
    if stop < first:
        return {}
    params = dict(
        symbol=symbol, interval="1h", startTime=first * 1000, endTime=stop * 1000 + 59999, limit=100
    )
    url = "https://fapi.binance.com/fapi/v1/klines"
    data = client.get(url, params=params).raise_for_status().json()
    times = list(range(first, stop + 1, 3600))
    if [row[0] for row in data] != [t * 1000 for t in times] or any(
        float(r[1]) <= 0 or int(r[8]) <= 0 for r in data
    ):
        raise ValueError(symbol + " 合约开盘价格或成交记录不完整")
    return {str(t): float(row[1]) for t, row in zip(times, data)}


def capture(market, folder, stop):
    trial = read(market / "synchronized/trial.json")
    first = trial["start"]
    symbols = trial["symbols"]
    assert first < stop <= trial["end"] and stop % 3600 == 0 and time.time() >= stop + 60
    folder.mkdir(parents=True, exist_ok=True)
    cache = {}
    with closing(readonly(market / "bars-1h.sqlite3")) as db:
        for symbol in symbols:
            rows = db.execute(
                "SELECT time,open FROM bars WHERE source='binance' AND symbol=? AND interval='1h' AND time BETWEEN ? AND ? ORDER BY time",
                (symbol, first, stop),
            ).fetchall()
            cache[symbol] = {str(t): px for t, px in rows}
    older = sorted(f for f in folder.glob("*.json") if f.stem.isdecimal() and int(f.stem) <= stop)
    if older:
        previous = read(older[-1])
        assert previous["symbols"] == symbols
        for name, row in previous["open"].items():
            for t, value in row.items():
                if t in cache[name]:
                    assert math.isclose(value, cache[name][t], abs_tol=1.0e-10)
                cache[name][t] = value
    url = "https://fapi.binance.com/fapi/v1/klines"
    with httpx.Client(proxy=os.environ.get("CHAINL_MARKET_PROXY"), trust_env=False, timeout=16.0) as client:

        def fetch(symbol):
            stamps = range(first, stop + 1, 3600)
            missing = [t for t in stamps if str(t) not in cache[symbol]]
            if not missing:
                return symbol, {}
            begin = max(first, min(missing) - 3600)
            result = open_prices(client, symbol, begin, stop)
            for t, v in result.items():
                if t in cache[symbol]:
                    assert math.isclose(cache[symbol][t], v, abs_tol=1.0e-10)
            time.sleep(0.24)
            return symbol, result

        with ThreadPoolExecutor(2) as workers:
            for name, new in workers.map(fetch, symbols):
                cache[name].update(new)
    payments = [list(x) for x in funding_rates(market, first, stop + 60) if x[0] in symbols]
    joined = {(r[0], r[1]): r for r in payments}
    assert len(joined) == len(payments) and all(len(v) == 1 + (stop - first) // 3600 for v in cache.values())
    for t in range(first, stop + 1, 3600):
        file = market / "synchronized/events" / str(t) / "funding.json"
        if t == trial["end"]:
            break
        rows = read(file)["rows"]
        assert all(joined.get((r[0], r[1])) == r for r in rows)
        assert len(rows) == sum(t * 1000 <= k[1] < (t + 60) * 1000 for k in joined)
    data = dict(first=first, stop=stop, symbols=symbols, open=cache, payments=payments, source=url)
    dest = folder / (str(stop) + ".json")
    frozen(dest, data)
    print(utc(stop), len(cache), len(cache[symbols[0]]), len(payments), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("market", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("end", type=int)
    args = parser.parse_args()
    capture(args.market, args.folder, args.end)
