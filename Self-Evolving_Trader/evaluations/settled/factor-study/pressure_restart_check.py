from pathlib import Path
import time
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.exit_capacity import estimate_capacity, exit_rule
from sim.basket import utc
from pressure_restart_bars import SPEC, KEY, RULE, BASE, ROOT, window
from pressure_forward_rotation import risk_at
from pressure_six_paper import signal, register


def stamp():
    return time.time_ns() // 1000000


def validate():
    assert digest(SPEC) == KEY and all(digest(Path(f)) == h for f, h in read(SPEC)["inputs"].items())
    assert register(False) == RULE["前次"]


def capacity(t, inputs):
    tape = window(t)
    assert tape.shape == (10080, 20, 8)
    frame = tape.reshape(168, 60, 20, 8)
    np.testing.assert_allclose(frame[:, -1, :, 3], inputs["close168"], atol=1.0e-8, rtol=1.0e-8)
    np.testing.assert_allclose(frame[:, :, :, 4:6].sum((1, 3)), inputs["volume168"], atol=1.0e-5, rtol=1.0e-8)
    np.testing.assert_allclose(frame[:, :, :, 5].sum(1), inputs["buy168"], atol=1.0e-5, rtol=1.0e-8)
    ticks = np.arange(t - 169 * 3600, t - 3600, 60)
    return {
        str(lag): estimate_capacity(
            ticks, tape[:, :, 4:6], t, inputs["lot"][0], exit_rule(lag, 0.01)
        ).tolist()
        for lag in (180, 600)
    }


def material(record):
    return {k: np.array(v) for k, v in record["data"].items()}


def former(t):
    old = []
    hashes = []
    for v in range(BASE, t, 3600):
        f = ROOT / "plans" / f"{v}.json"
        receipt = ROOT / "witness" / f"{v}.json"
        r = read(receipt)
        assert r["decision"] == digest(f) and r["received"] < v * 1000 and r["plan"] == KEY
        old.append(material(read(f)))
        hashes.append(digest(receipt))
    return old, hashes


def decision(t):
    return ROOT / "plans" / f"{t}.json"


def confirm(t, issue):
    validate()
    path = decision(t)
    record = read(path)
    assert record["boundary"] == t and record["plan"] == KEY and record["issued"] < t * 1000
    assert (
        record["source"] == digest(Path(__file__).with_name("pressure_restart_signal.py"))
        and record["inputs"]["market"] == t - 3600
    )
    data = material(record)
    previous, refs = former(t)
    assert record["previous"] == refs
    actual = signal([*previous, data], t)
    assert set(actual) == set(record["targets"])
    for k, goal in actual.items():
        np.testing.assert_allclose(record["targets"][k], goal, rtol=0.0, atol=1.0e-9)
    assert record["safety"] == risk_at(t, data["prices"])
    for k, qty in capacity(t, data).items():
        np.testing.assert_allclose(record["capacities"][k], qty, rtol=1.0e-12, atol=1.0e-6)
    receipt = ROOT / "witness" / f"{t}.json"
    if issue and not receipt.exists():
        now = stamp()
        assert record["issued"] <= now < t * 1000
        frozen(receipt, dict(decision=digest(path), received=now, plan=KEY, at=t))
    r = read(receipt)
    assert (
        r["decision"] == digest(path)
        and record["issued"] <= r["received"] < t * 1000
        and r["at"] == t
        and r["plan"] == KEY
    )
    print(utc(t), digest(receipt), round(t - r["received"] / 1000, 2), "剩余秒数")
    return record, data, digest(receipt)
