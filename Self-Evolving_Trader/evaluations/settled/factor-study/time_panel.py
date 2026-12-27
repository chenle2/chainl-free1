from __future__ import annotations

import hashlib
import numpy as np
from iteration_study import STUDY, matched, work, options, utc, atomic_json
from iteration_walk import checked, path_for
from sim.market_state import STATES

HERE = STUDY / "allocation"
SHOCKS = (1, 6, 24)
LEVELS = ("price", "liquid")


def orientation(folder, start, price):
    return folder / (utc(start)[:7] + ("-price" if price else "-liquid") + ".npz")


def exposure(target):
    district = np.zeros((len(target.hours), target.proposals.shape[-1]))
    valid = np.flatnonzero(np.arange(len(target.hours)) >= target.indices[0])
    rows = np.searchsorted(target.indices, valid, side="right") - 1
    district[valid] = target.proposals[0, rows]
    return district


def actual(panel, view, offset, length):
    begin = np.arange(offset, len(panel.time) - length)
    end = begin + length
    accrual = np.cumsum(panel.funding, axis=0)
    change = (panel.open[end] - panel.open[begin] - accrual[end] + accrual[begin]) / panel.open[begin]
    result = np.full((len(panel.time) - offset, len(panel.symbols)), np.nan)
    result[:-length] = np.where(view.live[begin], np.clip(change, -0.95, 0.95), 0.0)
    return result


def realized(context, p, offset, h):
    matrix = np.log(p.open[offset:])
    initial = matrix[:-h]
    move = matrix[h:] - initial
    group = np.median(move, 1)
    width = (move > 0).mean(1)
    deviation = context.matrix[offset - 2 : len(p.time) - h - 2, context.labels.index("market_vol")]
    speed = group / np.maximum(1.0e-8, deviation * np.sqrt(h))
    rolling = np.lib.stride_tricks.sliding_window_view(np.median(np.diff(matrix, axis=0), axis=1), h)
    risk = np.sqrt((rolling**2).mean(1)) / deviation
    truth = np.ones(len(matrix), dtype=int)
    v = truth[:-h]
    v[(speed < -0.75) & (width <= 0.4)] = 0
    v[(speed > 0.75) & (width >= 0.6)] = 2
    v[risk > 1.35] += 3
    truth[-h:] = -1
    return truth


def collect(phase):
    a, b, price, repeat = phase
    dest = orientation(HERE, a, price)
    if dest.is_file() and not repeat:
        with np.load(dest, allow_pickle=False) as old:
            assert old["start"] == a and old["end"] == b
            return [len(old["names"]), len(old["clock"])]
    names = []
    requested = []
    previous = []
    pnl = []
    for trial in matched(a, b, price):
        item = trial.profile
        baseline = checked(path_for(a) / (item.key + ".npz"))
        assert baseline.version == item.version and baseline.start == a and baseline.end == b
        proposal = trial.propose(item.lag())
        staled = trial.propose(item.lag() + 1)
        if not names:
            context = trial.context
            view = trial.market.view
            p = view.panel
            index = trial.market.first if price else trial.market.initial
            clock = p.time[index:]
            assert int(clock[0]) == a and int(clock[-1]) + 3600 == b
        assert np.array_equal(clock, proposal.hours)
        names.append(item.key)
        requested.append(exposure(proposal))
        previous.append(exposure(staled))
        pnl.append(baseline.reference)
    assert len(names) == (8 if price else 74)
    old = np.stack(pnl, axis=-1)
    regular = np.stack(requested, axis=1)
    lagged = np.stack(previous, axis=1)
    assert np.isfinite(regular).all() and abs(regular).sum(axis=-1).max() < 1.00001
    slots = index + np.arange(len(clock)) - 2
    features = np.column_stack([context.matrix, context.external.astype(float)])
    labels = list(context.labels) + [s + "_known" for s in ("basis", "interest", "accounts", "gap")]
    states = context.regime[slots]
    truth = np.column_stack([realized(context, p, index, h) for h in SHOCKS])
    outcomes = np.stack([actual(p, view, index, h) for h in SHOCKS], axis=1)
    assert np.all(clock == context.clock[slots] + 7200)
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as file:
        np.savez_compressed(
            file,
            start=a,
            end=b,
            names=names,
            labels=labels,
            states=states,
            market=STATES,
            horizons=SHOCKS,
            clock=clock,
            x=features[slots],
            x_late=features[slots - 1],
            later=context.regime[slots - 1],
            instant=regular,
            delayed=lagged,
            original=old,
            truth=truth,
            returns=outcomes,
            instruments=p.symbols,
            signal_time=context.clock[slots] + 3600,
            available=view.live[slots],
        )
    tmp.replace(dest)
    print(utc(a)[:7], len(names), len(clock), dest.stat().st_size, flush=True)
    return [len(names), len(clock)]


if __name__ == "__main__":
    HERE.mkdir(parents=True, exist_ok=True)
    args = options()
    work(args, collect)
    ver = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(HERE.glob("*.npz"))}
    atomic_json(HERE / "manifest.json", ver)
    print(len(ver), flush=True)
