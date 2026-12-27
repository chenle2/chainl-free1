from __future__ import annotations
from pathlib import Path
import sys
import math
import json
from hashlib import sha256
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from recovery_order import DIR, SEAL, KEY, TARGET, records


def verify(raw, folder, stamp):
    obj = json.loads(raw)
    assert (
        obj["until"] == stamp
        and obj["from_time"] == TARGET
        and obj["source"] == digest(Path(__file__).with_name("recovery_order.py"))
    )
    assert obj["initial"] == SEAL and obj["design"] == KEY
    assert all(digest(folder / k) == h for k, h in obj["tables"].items())
    assert all(digest(Path(k)) == h for k, h in obj["ledger"].items())
    row = next(item for item in records(folder / "comparison.csv") if item[0] == "limits-0")
    facts = obj.pop("primary")
    assert len(facts) == len(row) == 14 and facts[0] == row[0]
    for raw_value, display in zip(facts[1:], row[1:], strict=True):
        if raw_value is None:
            assert display == ""
        else:
            assert math.isfinite(raw_value) and abs(raw_value - float(display)) <= 5.01e-10
    assert (facts[-1] is None) == (stamp == TARGET)
    return obj, row, facts


def compare(stamp, device):
    assert device in ("mac", "cl-pve")
    folder = DIR / str(stamp)
    source = folder / "receipt.json"
    file = folder / "audited.json"
    local = source.read_bytes()
    if device == "mac":
        records_raw = {"mac": local.decode(), "cl-pve": sys.stdin.read()}
    else:
        records_raw = read(file)["original"]
    assert records_raw[device].encode() == local
    base, row, mac = verify(records_raw["mac"], folder, stamp)
    counterpart, other, pve = verify(records_raw["cl-pve"], folder, stamp)
    assert base == counterpart and row == other
    difference = max(
        [abs(a - b) for a, b in zip(mac[1:], pve[1:], strict=True) if a is not None and b is not None] + [0.0]
    )
    assert difference < 1.0e-9
    checksums = {k: sha256(v.encode()).hexdigest() for k, v in records_raw.items()}
    result = dict(
        **base,
        primary=row,
        original=records_raw,
        comparisons=checksums,
        largest_error=difference,
        verifier=digest(Path(__file__)),
    )
    frozen(file, result)
    assert read(file) == result
    print(stamp, len(base["tables"]), difference, digest(file))


if __name__ == "__main__":
    compare(int(sys.argv[1]), sys.argv[2])
