import hashlib
from zipfile import ZipFile

import pytest

from microstructure.rate_tape import extract_samples
from microstructure.watch import atomic_json
from sim.basket import timestamp
from sim.execution_prices import Pricing, SampledPrices
from sim.group_ledger import read


def archive(tmp_path, quantity, capacity):
    start = "2026-05-03T03:00:00Z"
    first = timestamp(start)
    file = tmp_path / "tape.zip"
    trades = [
        (0, 20000, 1.0, False),
        (180, 10000, 1.1, True),
        (185, 1000, 1.2, False),
        (214, 1200, 1.3, False),
        (220, 3000, 1.4, False),
        (1080, 80000, 1.5, False),
    ]
    content = ["transact_time,quantity,price,is_buyer_maker"]
    for delay, units, price, maker in trades:
        content.append(f"{(first + delay) * 1000},{units},{price},{str(maker).lower()}")
    with ZipFile(file, "w") as output:
        output.writestr("tape.csv", "\n".join(content))
    orders = [["large", start, "TESTUSDT", quantity, 1.0]]
    result = extract_samples(file, orders, 0.05, 900, (180,), capacity)
    return dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(), orders=result)


def test_unfillable_maximum_saves_available_volume_for_smaller_order(tmp_path):
    record = archive(tmp_path, 1556.0, 50000.0)
    path = tmp_path / "saved"
    path.mkdir()
    file = path / "quote.json"
    atomic_json(file, record)
    row = read(file)["orders"][0]
    assert row["slots"] == {} and set(row["partial_curves"]) == {"180"}
    tape = SampledPrices()
    tape.store(path)
    t = timestamp(row["time"])
    assert tape.get(t, "TESTUSDT", 1556.0, 180) is None
    assert tape.get(t, "TESTUSDT", 76.0, 60) is None
    assert tape.get(t, "TESTUSDT", -76.0, 180) is None
    assert tape.get(t, "TESTUSDT", 261.0, 180) is None
    px, ts, mode = tape.get(t, "TESTUSDT", 76.0, 180)
    assert px == pytest.approx((50 * 1.2 + 26 * 1.3) / 76)
    assert (ts, mode) == (t + 214, "extended")
    execution = Pricing(tape, dict(slippage=1.0, commission=5.0), 180, 20.0)
    for size in (1556.0, 76.0):
        execution(t, "TESTUSDT", size, 1.0, 100000.0, 0.1, True)
    assert [row[4] for row in execution.records] == ["estimated", "extended"]
    assert len(execution.missing) == 1


@pytest.mark.parametrize("reverse", [True, False])
def test_price_uses_longest_compatible_curve_independent_of_file_order(tmp_path, reverse):
    earlier = archive(tmp_path, 15.0, 20.0)
    more = archive(tmp_path, 1556.0, 50000.0)
    tape = SampledPrices()
    for item in [earlier, more] if reverse else [more, earlier]:
        tape.add(item)
    t = timestamp(more["orders"][0]["time"])
    assert tape.get(t, "TESTUSDT", 260.0, 180)[1] == t + 220
    assert tape.get(t, "TESTUSDT", 15.0, 180) == (1.2, t + 185, "tape")
    more["orders"][0]["partial_curves"]["180"]["curve"][0][1] = 0.95
    competing = SampledPrices()
    competing.add(earlier)
    with pytest.raises(ValueError, match="成交记录不一致"):
        competing.add(more)


def test_partial_data_cannot_be_promoted_to_a_complete_fill(tmp_path):
    record = archive(tmp_path, 1556.0, 50000.0)
    record["orders"][0]["delta"] = 1.0
    with pytest.raises(ValueError, match="全额成交"):
        SampledPrices().add(record)
