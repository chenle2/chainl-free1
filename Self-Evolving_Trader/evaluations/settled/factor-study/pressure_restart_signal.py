from __future__ import annotations
from pathlib import Path
import sys
import time
import numpy as np
from sim.entry_filter import FlowHistory, PositionInputs, select_month, candidate
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.exit_capacity import estimate_capacity, exit_rule
from sim.basket import utc
from sim import paper
from pressure_restart_bars import SPEC, KEY, RULE, BASE, END, ROOT, NAMES, window
from pressure_recent_sources import directions, TRIGGERS
from pressure_forward_market import EXTRA
from pressure_forward_rotation import daily_interest, risk_at
from pressure_six_paper import signal, register
from fresh_trial import coverage, source_view, prior, DEST, REFERENCE, ANCHOR
from pressure_now import rawproof
from pressure_cash_signal import check


def stamp():
    return time.time_ns() // 1000000


def validate():
    assert digest(SPEC) == KEY and all(digest(Path(f)) == h for f, h in read(SPEC)["inputs"].items())
    assert register(False) == RULE["前次"]


def prepare(state, t):
    view, btc = source_view(state, read(DEST / "trial.json"), t)
    p = view.panel
    assert tuple(p.symbols) == NAMES
    assert p.time[-1] == t - 7200
    positions, receipt = rawproof(p, t)
    assert receipt["received"] < t * 1000
    earlier = TRIGGERS + [1798408800] + list(range(BASE, t + 1, 3600))
    pairs, records = coverage(p, t, (ANCHOR - int(p.time[0])) // 3600 - 44, earlier)
    stamps = np.arange(t - 18000, t + 1, 3600)
    raw = directions(pairs, view, btc, prior(DEST, REFERENCE), stamps)
    data = PositionInputs(
        stamps, raw, p.time, p.close, view.live, positions[:, :, 1], positions[:, :, 0], positions[:, :, 2]
    )
    values, cash = check(t, p.close[-168:])
    amount = np.full((174, 20), np.nan)
    taker = amount.copy()
    amount[-168:] = values
    for j, name in enumerate(NAMES):
        item = read(EXTRA / "observations" / str(t) / (name + ".json"))
        if item["available"]:
            buy = np.array([float(v[10]) for v in item["klines"]])
            taker[-168:, j] = np.where(np.isfinite(values[:, j]), buy, np.nan)
    flow = FlowHistory(p.time[-174:], p.volume[-174:], p.buy[-174:], amount, taker)
    call = select_month(data, flow, candidate())
    prior_day = daily_interest(t)
    info = dict(
        direction=raw[-1],
        proposal=call.without_filter[-1],
        score=call.position_score[-1],
        crowded=call.position_warning[-1],
        opposed=call.pressure_warning[-1],
        oi=prior_day,
        lot=np.stack((view.step, view.minimum, view.min_amount)),
        volume=view.volume[-1],
        tick=np.broadcast_to(p.ticks, p.close.shape)[-1],
        prices=p.close[-25:],
        volume168=p.volume[-168:],
        buy168=p.buy[-168:],
        close168=p.close[-168:],
    )
    assert all(np.isfinite(v).all() for v in info.values())
    return info, dict(
        snapshots=records["inputs"], spot=cash["received"], derivative=receipt["received"], market=t - 3600
    )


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


def before(t, state):
    validate()
    assert BASE <= t < END and t % 3600 == 0
    dest = decision(t)
    if not dest.exists():
        row, checks = prepare(state, t)
        previous, refs = former(t)
        weights = signal([*previous, row], t)
        bounds = capacity(t, row)
        risk = risk_at(t, row["prices"])
        due = paper.expected_payments(t, NAMES)
        issued = stamp()
        assert max(checks["spot"], checks["derivative"]) <= issued < t * 1000
        frozen(
            dest,
            dict(
                boundary=t,
                issued=issued,
                plan=KEY,
                previous=refs,
                source=digest(Path(__file__)),
                inputs=checks,
                data={k: v.tolist() for k, v in row.items()},
                safety=risk,
                capacities=bounds,
                targets=weights,
                due=due,
            ),
        )
    print("新时段方案", utc(t), digest(dest), read(dest)["issued"], read(dest)["due"])


def confirm(t, issue):
    validate()
    path = decision(t)
    record = read(path)
    assert record["boundary"] == t and record["plan"] == KEY and record["issued"] < t * 1000
    assert record["source"] == digest(Path(__file__)) and record["inputs"]["market"] == t - 3600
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


if __name__ == "__main__":
    before(int(sys.argv[1]), Path(sys.argv[2]))
