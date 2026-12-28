from __future__ import annotations
import numpy as np
from sim.group_ledger import read
from sim.regime_observation import digest
from pressure_recent_sources import BEGIN, STOP, TRIGGERS, decide, directions
from pressure_recent_replay import allocation
from pressure_forward_market import NAMES, EXTRA
from pressure_cash_signal import check
from pressure_restart_bars import prices, BASE
from pressure_restart_check import confirm
from pressure_forward_rotation import risk_at, daily_interest
from fresh_trial import source_view, coverage, prior, REFERENCE, DEST, ANCHOR, OBS
from microstructure.position_rest import align
from pressure_audit import HOME

OLD = HOME / "recent-replay-96"


def append_blocks(when, observations, spot, view):
    before = when - 3600
    p = view.panel
    right = int(np.searchsorted(p.time, before))
    cash, proof = check(when, p.close[right - 168 : right])
    table = read(OBS / str(when) / "issued.json")
    receipt = read(OBS / str(when) / "receipt.json")
    assert receipt["sha256"] == digest(OBS / str(when) / "issued.json") and receipt["received"] < when * 1000
    count = (when - STOP) // 3600
    for j, name in enumerate(NAMES):
        entry = OBS / str(when) / (name + ".json")
        assert digest(entry) == table["sha256"][entry.name]
        item = read(entry)
        values = align(item["position"], item["first"], item["until"]).reshape(-1, 12, 6)
        assert item["until"] == before and len(values) == 25
        valid = (values > 0.0) & np.isfinite(values)
        size = valid.sum(1)
        normal = np.log(np.where(valid, values, 1.0)).sum(1) / np.maximum(1, size)
        normal[size < 8] = np.nan
        location = observations[74 + count : 99 + count, j]
        current = values[:, :, 0]
        clean = valid[:, :, 0]
        normal[:, 0] = np.log(np.where(clean, current, 1.0)).sum(axis=1) / clean.sum(axis=1)
        missing = ~np.isfinite(location)
        location[missing] = normal[missing]
        raw = read(EXTRA / "observations" / str(when) / (name + ".json"))
        if not raw["available"]:
            continue
        purchased = np.array([float(v[10]) for v in raw["klines"]])
        current = np.column_stack((cash[:, j], np.where(np.isfinite(cash[:, j]), purchased, np.nan)))
        part = spot[75 + count : 243 + count, j]
        usable = ~np.isfinite(part) & np.isfinite(current)
        part[usable] = current[usable]
    return dict(
        position=receipt["sha256"],
        cash=digest(EXTRA / "observations" / str(when) / "observed.json"),
        received=proof["received"],
    )


def sources(state, t):
    assert BASE <= t and t % 3600 == 0 and (STOP - BEGIN) // 3600 == 69
    archive = OLD / "replay.npz"
    assert digest(archive) == read(OLD / "proof.json")["observations"]
    view, reference = source_view(state, read(DEST / "trial.json"), t)
    p = view.panel
    assert tuple(p.symbols) == NAMES
    timeline = np.arange(BEGIN - 5 * 3600, t + 3600, 3600)
    n = len(timeline)
    positions = np.full((n + 24, 20, 6), np.nan)
    amount = np.full((n + 168, 20, 2), np.nan)
    with np.load(archive, allow_pickle=False) as z:
        positions[:99] = z["interest"]
        amount[:243] = z["cash"]
        original = z["steps"]
        lot = z["lot"]
    events = [STOP + 3600, *range(BASE, t + 1, 3600)]
    evidence = [append_blocks(h, positions, amount, view) for h in events]
    pairs, _ = coverage(p, t, (ANCHOR - int(p.time[0])) // 3600 - 44, TRIGGERS + events)
    weights = directions(pairs, view, reference, prior(DEST, REFERENCE), timeline)
    np.testing.assert_allclose(weights[:75], original, rtol=0.0, atol=1.0e-9)
    np.testing.assert_array_equal(lot, np.stack((view.step, view.minimum, view.min_amount)))
    assert np.isfinite(positions[:, :, [0, 2, 3, 4]]).all()
    decision = decide(view, weights, positions, amount, n)
    for h in range(BASE, t + 1, 3600):
        _, row, proof = confirm(h, False)
        index = (h - BEGIN) // 3600 + 5
        np.testing.assert_allclose(decision.without_filter[index], row["proposal"], atol=1.0e-8, rtol=0.0)
        np.testing.assert_array_equal(decision.position_warning[index], row["crowded"])
        np.testing.assert_array_equal(decision.pressure_warning[index], row["opposed"])
        np.testing.assert_array_equal(row["oi"], daily_interest(h))
        start = max(0, 99 - index)
        np.testing.assert_allclose(
            row["oi"][start:], positions[index + start : index + 25, :, 0], rtol=0.0, atol=1.0e-7
        )
        evidence.append(proof)
    dataset = view, weights, positions, None, amount, None, decision
    return dataset, evidence


def bundle(state, t):
    data, evidence = sources(state, t)
    n = (t - BEGIN) // 3600
    targets, blocked, exit_mask = allocation(data, 52, 0, n + 1)
    q, _, _ = allocation(data, 52, 0, 69)
    np.testing.assert_allclose(q, targets[:69], rtol=0.0, atol=1.0e-9)
    bank = read(OLD / "proof.json")
    assert bank["files"]["decisions.csv"] == digest(OLD / "decisions.csv")
    from pressure_audit import tab

    recorded = tab(OLD / "decisions.csv")
    early = recorded[(recorded.偏移 == 0) & (recorded.策略 == 52)]
    np.testing.assert_allclose(q, early[list(NAMES)].values, atol=1.0e-8, rtol=0.0)
    return targets, blocked, exit_mask, evidence, data


def market(inputs, t):
    p = inputs[0].panel
    instrument = inputs[0]
    tick = np.broadcast_to(p.ticks, p.close.shape)
    n = (t - BEGIN) // 3600
    archive = OLD / "replay.npz"
    with np.load(archive, allow_pickle=False) as z:
        tape = np.concatenate(
            [
                z["prices"],
                prices(BASE - 3600).reshape(-1, 60, 20, 8),
                *[prices(h)[None, :, :, :] for h in range(BASE, t + 1, 3600)],
            ]
        )
        lot = z["lot"]
        reference = z["frame"]
    assert len(tape) == n
    hours = []
    guard = []
    for j, h in enumerate(range(BEGIN, t, 3600)):
        k = int(p.time.searchsorted(h - 3600)) + 1
        assert p.time[k - 2] == h - 7200
        params = risk_at(h, p.close[k - 26 : k - 1])["8"]
        guard.append(np.where(params["flag"], p.close[k - 2], 0.0))
        prev = p.close[k - 1] if k - 1 < len(p.time) else tape[j - 1, -1, :, 3]
        values = np.column_stack(
            (
                tape[j, 0, :, 0],
                tape[j, -1, :, 3],
                np.zeros(20),
                instrument.volume[k - 2],
                tick[k - 2],
                np.ones(20),
                prev,
            )
        )
        hours.append(values)
    frames = np.stack(hours)
    np.testing.assert_allclose(
        frames[:69, :, [0, 1, 3, 4, 5, 6]], reference[:, :, [0, 1, 3, 4, 5, 6]], atol=1.0e-7, rtol=1.0e-9
    )
    return frames, lot, np.stack(guard), tape
