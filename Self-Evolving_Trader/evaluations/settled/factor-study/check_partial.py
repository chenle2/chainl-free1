from tempfile import TemporaryDirectory
from pathlib import Path
import os, httpx
from sim.group_ledger import read, frozen
from sim.execution_prices import SampledPrices
from sim.regime_observation import digest
from microstructure.rate_tape import extract_samples
from microstructure.transactions import request_archive
from depth_wait import EXECUTION, KEY, ORDER, SYMBOL, LAG, AUX, LOCATION, WaitForDepth


def main():
    plan = read(LOCATION)
    big = read(EXECUTION / f"year3-tape/tape-check/{KEY}.json")
    small = read(EXECUTION / f"siren-small-order/tape-check/{KEY}.json")
    assert plan["tape"] == big["sha256"] == small["sha256"]
    if not (AUX / "partial.json").exists():
        with (
            httpx.Client(proxy=os.environ.get("CHAINL_MARKET_PROXY"), trust_env=False, timeout=35) as c,
            TemporaryDirectory() as f,
        ):
            file = Path(f) / "trades.zip"
            assert request_archive(c, big["url"], file) == plan["tape"]
            data = extract_samples(file, big["input"], 0.05, 900, (0, 60, 180), 50000.0)
            packet = dict(sha256=plan["tape"], url=big["url"], orders=data)
        frozen(AUX / "partial.json", packet)
    record = read(AUX / "partial.json")
    assert record["sha256"] == plan["tape"]
    smaller = SampledPrices()
    smaller.add(small)
    actual = SampledPrices()
    actual.add(record)
    assert actual.get(ORDER, SYMBOL, 1556.0, LAG) is None
    for qty in (1.0, 76.0, 100.0, 500.0, 1000.0, 1339.0):
        assert actual.get(ORDER, SYMBOL, qty, LAG) == smaller.get(ORDER, SYMBOL, qty, LAG)
    for order in [(record, small), (small, record)]:
        extended = WaitForDepth()
        for p in order:
            extended.add(p)
        first = extended.get(ORDER, SYMBOL, 76.0, LAG)
        second = extended.get(ORDER, SYMBOL, 1556.0, LAG)
        assert len(extended.extra) == 1 and extended.extra[0][2] == 1556.0
        assert first[2] == "extended" and second[2] == "book"
        print(first, second)
    print(digest(AUX / "partial.json"))


if __name__ == "__main__":
    main()
