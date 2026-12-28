from __future__ import annotations
import time
import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import httpx
import numpy as np
from live_inputs import request
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.basket import utc
from pressure_forward_market import frame, NAMES
from pressure_mark_restore import validate
from pilot_signal_freeze import ROOT, SPEC, KEY

START = SPEC["起始"] + 900
INTERVAL = 900


def interval(end):
    assert START < end <= SPEC["截止"] and (end - START) % INTERVAL == 0
    return (end - INTERVAL - 60 if end == START + INTERVAL else end - INTERVAL), end


def capture(end):
    begin, stop = interval(end)
    assert time.time() >= stop
    area = ROOT / "minutes" / str(end)
    file = area / "receipt.json"

    def collect(pair):
        venue, symbol = pair
        f = area / f"{venue}-{symbol}.json"
        if not f.exists():
            query = dict(
                interval="1m",
                symbol=symbol,
                startTime=begin * 1000,
                endTime=end * 1000 - 1,
                limit=(end - begin) // 60,
            )
            if venue == "spot":
                reply = client.get("https://api.binance.com/api/v3/klines", params=query)
                reply.raise_for_status()
                rows = reply.json()
            else:
                rows = request(
                    client, "/fapi/v1/" + ("klines" if venue == "perp" else "markPriceKlines"), query
                )
            if venue == "mark":
                validate(rows, begin, end)
            else:
                frame(rows, begin, end)
            frozen(
                f,
                dict(
                    symbol=symbol,
                    venue=venue,
                    begin=begin,
                    stop=end,
                    received=time.time_ns() // 1000000,
                    rows=rows,
                ),
            )
            time.sleep(0.15)
        paid = read(f)
        assert (
            paid["begin"] == begin
            and paid["stop"] == end
            and paid["symbol"] == symbol
            and paid["venue"] == venue
        )
        assert paid["received"] >= stop * 1000
        rows = paid["rows"]
        values = validate(rows, begin, end)[:, 1:] if venue == "mark" else frame(rows, begin, end)
        return values, digest(f)

    if not file.exists():
        intent = read(Path("evaluations/live/pilot-eighty") / str(SPEC["起始"]) / "intent.json")
        spot = intent["rules"]["spot"]["rules"]
        pairs = [(g, s) for g in ("perp", "mark", "spot") for s in NAMES if g != "spot" or s in spot]
        with (
            httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], trust_env=False, timeout=14.0) as client,
            ThreadPoolExecutor(max_workers=3) as pool,
        ):
            evidence = dict(zip(pairs, pool.map(collect, pairs), strict=True))
        tables = {}
        for venue in ("perp", "mark", "spot"):
            block = np.full(((end - begin) // 60, 20, 4 if venue == "mark" else 8), np.nan)
            for j, symbol in enumerate(NAMES):
                if (venue, symbol) in evidence:
                    block[:, j] = evidence[venue, symbol][0]
            tables[venue] = block
        ready = area / "archive.npz"
        np.savez_compressed(ready, **tables)
        frozen(
            file,
            dict(
                plan=KEY,
                start=begin,
                end=end,
                names=list(NAMES),
                source=digest(Path(__file__)),
                captured=time.time_ns() // 1000000,
                raw={v + "-" + s: h for (v, s), (_, h) in evidence.items()},
                bars=digest(ready),
            ),
        )
    print("盘中价格", utc(end), digest(file), history(end)["perp"].shape)


def history(end):
    area = ROOT / "minutes" / str(end)
    proof = read(area / "receipt.json")
    assert proof["plan"] == KEY and proof["end"] == end and proof["start"] == interval(end)[0]
    assert proof["names"] == list(NAMES) and proof["source"] == digest(Path(__file__))
    f = area / "archive.npz"
    assert proof["bars"] == digest(f)
    with np.load(f, allow_pickle=False) as z:
        result = {k: z[k] for k in ("perp", "mark", "spot")}
    assert np.isfinite(result["perp"]).all() and np.isfinite(result["mark"]).all()
    return result


if __name__ == "__main__":
    capture(int(sys.argv[1]))
