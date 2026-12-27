from hashlib import sha256
from zipfile import ZipFile
from copy import deepcopy
import pytest

from microstructure.rate_depth import extract, reuse
from microstructure.depth_integrity import inspect_depth
from sim.basket import timestamp
from sim.depth_cost import prices_for
from sim.execution_prices import SampledPrices, Pricing


def snapshots(folder):
    moment = "2026-09-04T12:00:00Z"
    market = timestamp(moment)
    raw = ["timestamp,percentage,depth,notional"]
    for lag in (0, 1, 3):
        for width, amount, mid in (
            (-0.2, 500, 85.5),
            (0.2, 500, 82.2 if lag == 0 else 85.7),
            (-1.0, 2000, 85.3),
            (1.0, 2000, 86.0),
        ):
            raw.append(f"2026-09-04 12:{lag:02}:04,{width},{amount},{mid * amount}")
    path = folder / "raw.zip"
    with ZipFile(path, "w") as z:
        z.writestr("depth.csv", "\n".join(raw))
    signals = [["a", moment, "TESTUSDT", 100.0, 85.0]]
    packet = dict(sha256=sha256(path.read_bytes()).hexdigest(), orders=extract(path, signals))
    return packet, market, signals


def test_crossed_aggregates_are_removed_at_capture_and_historical_replay(tmp_path):
    record, stamp, orders = snapshots(tmp_path)
    entry = record["orders"][0]
    assert set(entry["slots"]) == {"60", "180"} and "0" in entry["excluded_bands"]
    del entry["excluded_bands"]
    entry["slots"]["0"] = entry["bands"]["0"]["asks"][0]
    assert reuse({"snapshot": record}, orders) is None
    quotes = prices_for({"verified": {"snapshot": record}}, "a")
    assert "0" not in next(iter(quotes.values()))
    pool = SampledPrices()
    pool.add(record)
    assert pool.get(stamp, "TESTUSDT", 100.0, 0) is None and pool.get(stamp, "TESTUSDT", -100.0, 0) is None
    assert pool.get(stamp, "TESTUSDT", 100.0, 60) == (85.7, stamp + 64, "book")
    assert (stamp, "TESTUSDT", 0) in pool.excluded
    cost = Pricing(pool, dict(slippage=1.0, commission=5.0), 0, 20.0)
    cost(stamp, "TESTUSDT", 100.0, 85.0, 10000.0, 1.0, True)
    assert len(cost.missing) == 1
    pool.add(
        dict(
            sha256=record["sha256"],
            orders=[
                dict(
                    time=orders[0][1],
                    symbol="TESTUSDT",
                    delta=100.0,
                    slots={
                        "0": dict(
                            source="aggTrades",
                            curve=[[100.0, 85.65, (stamp + 3) * 1000]],
                            fraction=0.05,
                            seconds=30,
                        )
                    },
                )
            ],
        )
    )
    value, at, source = pool.get(stamp, "TESTUSDT", 100.0, 0)
    assert value == pytest.approx(85.65) and (at, source) == (stamp + 3, "tape")


@pytest.mark.parametrize("first", [True, False])
def test_partial_legacy_archives_cannot_restore_rejected_side(tmp_path, first):
    record, stamp, _ = snapshots(tmp_path)
    one = deepcopy(record)
    order = one["orders"][0]
    order["slots"] = {"0": order["bands"]["0"]["asks"][0]}
    del order["bands"], order["excluded_bands"]
    pool = SampledPrices()
    for sample in [one, record] if first else [record, one]:
        pool.add(sample)
    assert pool.get(stamp, "TESTUSDT", 1.0, 0) is None


def test_aggregated_bands_require_aligned_time_and_monotone_levels(tmp_path):
    data, _, _ = snapshots(tmp_path)
    levels = data["orders"][0]["bands"]["60"]
    assert inspect_depth(levels) is None
    for field, new in (("quantity", 400), ("px", 85.4), ("stamp", 0)):
        invalid = deepcopy(levels)
        invalid["asks"][1][field] = new
        assert inspect_depth(invalid)
