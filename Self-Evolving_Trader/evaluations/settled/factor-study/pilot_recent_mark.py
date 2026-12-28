from __future__ import annotations
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import os
import httpx
import numpy as np
from pressure_audit import HOME
from pressure_forward_market import NAMES
from pressure_mark_restore import validate
from pressure_recent_sources import BEGIN
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from live_inputs import request

PLAN = HOME / "account-recent-112.json"
ROOT = PLAN.with_suffix("")
KEY = "699c67ba5f162423e8d50f0355f43762101f632bc274d05adb37c1346a51ff81"
SPEC = read(PLAN)["design"]
STOP = SPEC["额外结束"]


def download(client, symbol):
    start = BEGIN
    end = STOP
    records = {}
    periods = []
    for a in range(start, end, 480 * 60):
        b = min(a + 480 * 60, end)
        name = f"{symbol}-{a}.json"
        f = ROOT / "market" / name
        if not f.exists():
            query = dict(
                symbol=symbol, interval="1m", startTime=a * 1000, endTime=b * 1000 - 1, limit=(b - a) // 60
            )
            values = request(client, "/fapi/v1/markPriceKlines", query)
            validate(values, a, b)
            frozen(f, dict(symbol=symbol, start=a, stop=b, values=values, received=time.time_ns() // 1000000))
            time.sleep(0.31)
        row = read(f)
        assert (
            row["start"] == a and row["stop"] == b and row["symbol"] == symbol and row["received"] >= b * 1000
        )
        periods.append(validate(row["values"], a, b)[:, 1:])
        records[name] = digest(f)
    funding = ROOT / "market" / (symbol + "-funding.json")
    if not funding.exists():
        result = request(
            client,
            "/fapi/v1/fundingRate",
            dict(symbol=symbol, startTime=start * 1000, endTime=end * 1000 - 1, limit=500),
        )
        frozen(
            funding,
            dict(symbol=symbol, start=start, end=end, values=result, received=time.time_ns() // 1000000),
        )
    info = read(funding)
    rate = np.zeros((end - start) // 3600)
    used = []
    for entry in info["values"]:
        assert entry["symbol"] == symbol
        hour, delay = divmod(int(entry["fundingTime"]) - start * 1000, 3600000)
        assert 0 <= hour < len(rate) and delay < 60000 and hour not in used
        price = float(entry["markPrice"])
        assert price > 0.0
        rate[hour] = price * float(entry["fundingRate"])
        used.append(hour)
    assert len(used) > 0 and info["end"] == STOP
    records[funding.name] = digest(funding)
    return np.concatenate(periods), rate, records


def main():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items())
    (ROOT / "market").mkdir(exist_ok=True, parents=True)
    with (
        httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], trust_env=False, timeout=16.0) as client,
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        result = list(pool.map(lambda name: download(client, name), NAMES))
    marks = np.stack([q[0] for q in result], axis=1).reshape(-1, 60, 20, 4)
    rates = np.stack([q[1] for q in result], axis=1)
    assert marks.shape == (74, 60, 20, 4) and rates.shape == (74, 20)
    data = ROOT / "reference.npz"
    prior = HOME / "recent-replay-96/replay.npz"
    with np.load(prior, allow_pickle=False) as z:
        conflicts = abs(z["frame"][:, :, 2] - rates[:69])
    if not data.exists():
        np.savez_compressed(data, marks=marks, fees=rates, names=np.array(NAMES))
    with np.load(data, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["fees"], rates)
        np.testing.assert_array_equal(z["marks"], marks)
    frozen(
        ROOT / "source.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            file=digest(data),
            entries=[q[2] for q in result],
            differences=int((conflicts > 1.0e-8).sum()),
            maxdiff=float(conflicts.max()),
        ),
    )
    print("标记与资金费", marks.shape, len(result), (conflicts > 1.0e-8).sum(), conflicts.max())


if __name__ == "__main__":
    main()
