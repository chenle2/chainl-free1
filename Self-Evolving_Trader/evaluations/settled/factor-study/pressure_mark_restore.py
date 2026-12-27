from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path
import time
from datetime import datetime, timezone, timedelta
import os
import httpx
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import frozen, read
from sim.rotation_select import shift
from pressure_mark_archives import DIR, KEY
from pressure_audit import tab
from live_inputs import request

DEST = DIR / "restored"


def validate(rows, a, b):
    grid = np.arange(a, b, 60, dtype=np.int64)
    assert np.array_equal(grid * 1000, [int(k[0]) for k in rows])
    assert np.array_equal(grid * 1000 + 59999, [int(k[6]) for k in rows])
    marks = np.array([[float(v) for v in r[1:5]] for r in rows])
    assert np.isfinite(marks).all() and marks.min() > 0.0
    assert np.all(marks.max(1) == marks[:, 1]) and np.all(marks.min(1) == marks[:, 2])
    return np.column_stack((grid, marks))


def query(client, symbol, a, b):
    f = DEST / "raw" / symbol / (str(a) + ".json")
    if not f.exists():
        params = dict(
            symbol=symbol, interval="1m", startTime=a * 1000, endTime=b * 1000 - 1, limit=(b - a) // 60
        )
        items = request(client, "/fapi/v1/markPriceKlines", params)
        validate(items, a, b)
        frozen(f, dict(rows=items, requested=params, ts=time.time_ns() // 1000000))
        time.sleep(0.4)
    obj = read(f)
    assert obj["requested"]["symbol"] == symbol
    return validate(obj["rows"], a, b), str(f.relative_to(DEST)), digest(f)


def main(n):
    assert 1 <= n <= 3
    receipt = read(DIR / "sources.json")
    assert receipt["table"] == digest(DIR / "collect.csv")
    missing = [(r.合约, r.时段) for r in tab(DIR / "collect.csv").itertuples() if r.核对 == "无档案"]
    output = {}
    with (
        httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], trust_env=False, timeout=20.0) as client,
        ThreadPoolExecutor(max_workers=n) as pool,
    ):
        for sym, period in missing:
            date = datetime.strptime(period, "%Y-%m" if len(period) == 7 else "%Y-%m-%d").replace(
                tzinfo=timezone.utc
            )
            first = int(date.timestamp())
            end = shift(first, 1) if len(period) == 7 else int((date + timedelta(days=1)).timestamp())
            work = [pool.submit(query, client, sym, t, min(end, t + 60000)) for t in range(first, end, 60000)]
            completed = [task.result() for task in work]
            rows = np.vstack([part[0] for part in completed])
            np.testing.assert_array_equal(np.arange(first, end, 60), rows[:, 0])
            f = DEST / (sym + "-" + period + ".npy")
            np.save(f, rows, allow_pickle=False)
            output[f.name] = dict(digest=digest(f), count=len(rows), parts={r[1]: r[2] for r in completed})
            print(sym, period, len(rows), len(work), flush=True)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY, program=digest(Path(__file__)), original=digest(DIR / "sources.json"), archives=output
        ),
    )
    print("补充归档", len(output))


if __name__ == "__main__":
    main(int(sys.argv[1]))
