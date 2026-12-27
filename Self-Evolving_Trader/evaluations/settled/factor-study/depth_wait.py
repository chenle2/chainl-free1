from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import math, os
import httpx
import pandas as pd
from microstructure.transactions import request_archive
from sim.basket import utc, timestamp
from sim.group_ledger import frozen, read
from hashlib import sha256
from sim.execution_prices import SampledPrices
from assemble import ROOT

EXECUTION = Path("evaluations/settled/carry-share/execution")
AUX = ROOT / "iteration/wait"
KEY = "SIRENUSDT_2026-05-03"
ORDER = timestamp("2026-05-03T03:00:00Z")
BUDGET = 900
LAG = 180
SIDE = True
SYMBOL = "SIRENUSDT"
LOCATION = AUX / (KEY + ".json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def probe():
    spec = read(AUX / "rule.json")
    assert spec["limit"] == BUDGET and spec["delay"] == LAG and spec["when"] == ORDER and spec["day"] == KEY
    old = EXECUTION / f"year0-depth/depth-check/{KEY}.json"
    prior = read(old)
    tape = read(EXECUTION / f"year3-tape/tape-check/{KEY}.json")
    book = SampledPrices()
    book.add(prior)
    book.add(tape)
    quantity = spec["size"]
    assert book.get(ORDER, SYMBOL, quantity, 0) and book.get(ORDER, SYMBOL, quantity, 60)
    assert book.get(ORDER, SYMBOL, quantity, LAG) is None
    with (
        httpx.Client(trust_env=False, proxy=os.environ.get("CHAINL_MARKET_PROXY"), timeout=35) as c,
        TemporaryDirectory() as d,
    ):
        f = Path(d) / "depth.zip"
        file = Path(d) / "tape.zip"
        assert request_archive(c, prior["url"], f) == prior["sha256"]
        assert request_archive(c, tape["url"], file) == tape["sha256"]
        depth = pd.read_csv(f, compression="zip")
        trades = pd.read_csv(
            file, compression="zip", usecols=["quantity", "price", "transact_time", "is_buyer_maker"]
        )
    start = ORDER + LAG
    times = (
        pd.to_datetime(depth.timestamp, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")
    ) // pd.Timedelta(seconds=1)
    depth["clock"] = times
    selected = depth[
        (times >= start)
        & (times < start + BUDGET)
        & (depth.percentage > 0)
        & (depth.percentage <= 1)
        & (depth.depth > 0)
        & (depth.notional > 0)
    ]
    assert trades.is_buyer_maker.dtype == bool
    volume = trades[
        (trades.transact_time >= start * 1000)
        & (trades.transact_time < (start + BUDGET) * 1000)
        & (~trades.is_buyer_maker)
    ]
    available = float(volume.quantity.sum() * 0.05)
    assert available < quantity
    result = []
    for row in selected.sort_values(["clock", "percentage"]).itertuples():
        price = float(row.notional / row.depth)
        entry = [int(row.clock), float(row.percentage), float(row.depth), price]
        assert all(math.isfinite(x) and x > 0 for x in entry)
        result.append(entry)
    assert result and all(r[0] - start > 30 for r in result if r[2] >= quantity)
    eligible = next(x for x in result if x[2] >= quantity)
    frozen(
        LOCATION,
        dict(
            rule=digest(AUX / "rule.json"),
            depth=prior["sha256"],
            tape=tape["sha256"],
            volume=available,
            first=eligible,
            ladders=result,
        ),
    )
    print(digest(LOCATION), len(result), available, eligible, eligible[0] - start)


class WaitForDepth(SampledPrices):
    def __init__(self):
        super().__init__()
        self.extra = []
        self.data = read(LOCATION)
        assert self.data["rule"] == digest(AUX / "rule.json")

    def get(self, stamp, symbol, quantity, lag):
        quote = super().get(stamp, symbol, quantity, lag)
        if quote is not None or (stamp, symbol, lag, quantity > 0) != (ORDER, SYMBOL, LAG, SIDE):
            return quote
        match = next((row for row in self.data["ladders"] if row[2] >= quantity), None)
        if match is None:
            return None
        seen, band, size, unit = match
        if not 31 <= seen - stamp - lag < BUDGET:
            raise ValueError("补充行情时间与委托不符")
        self.extra.append(
            [
                utc(stamp),
                symbol,
                quantity,
                lag,
                utc(seen),
                seen - stamp - lag,
                band,
                size,
                unit,
                self.data["volume"],
                self.data["depth"],
            ]
        )
        return unit, seen, "book"


if __name__ == "__main__":
    probe()
