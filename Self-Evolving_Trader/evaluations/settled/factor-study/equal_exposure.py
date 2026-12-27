from __future__ import annotations
from collections import deque
from pathlib import Path
import math
import numpy as np
import pandas as pd
from sim.group_ledger import read
from sim.regime_observation import digest
from shared_ledger import ROOT, run_path, result

KEY = "9659a17762232eba90af2808d39dc194a8552b45a4bcc13b919ea1d49fbb90fa"
PLAN = ROOT / "allocation-timing.json"
DIR = ROOT / "allocation-timing"
PRIOR = ROOT / "review-allocation"
SPEC = read(PLAN)["design"]
SCENARIOS = (*SPEC["scopes"], "事后持仓匹配复盘", "事后持仓匹配定比", "另一合约池复盘份额")
DEFAULT = 1.0 / 3.0
SIZE = 7500.0
HOUR = 3600


def setup():
    assert digest(PLAN) == KEY and len(SCENARIOS) == 9
    assert all(digest(Path(k)) == v for k, v in read(PLAN)["sources"].items())


def prior(year, omit, tier):
    folder = PRIOR / f"{tier}-{year}-{omit}"
    path = folder / "verified.json"
    registry = read(path)
    assert digest(path) == read(PRIOR / "assessment.json")["receipts"][folder.name]
    assert all(digest(folder / k) == v for k, v in registry["files"].items())
    assert registry["failed"] == 0
    profiles = pd.read_csv(folder / "profiles.csv", float_precision="round_trip")
    decisions = pd.read_csv(folder / "learning.csv", float_precision="round_trip")
    with np.load(folder / "hours.npz", allow_pickle=False) as data:
        states = data["net"]
    source = {}
    for (phase, lag), times in decisions.groupby(["起点", "延迟"]):
        a = profiles[(profiles.起点 == phase) & (profiles.延迟 == lag)]
        required = {}
        for k in [0, 8]:
            match = a[a.版本 == k]
            assert len(match) == 1
            idx = match.index[0]
            row = match.iloc[0]
            required[k] = (states[idx], row.成交数, row.交易成本, row.平均反弹份额)
        records = times.sort_values("时间")
        evidence = {int(r.时间): float(r.整体复盘) for r in records.itertuples()}
        assert len(evidence) == len(times)
        source[phase, lag] = required, evidence
    return source, digest(path)


def parameters(months, signals, other, mean_weight):
    flags = []
    active = {}
    known = deque()
    for a, b, v, decision, on in months:
        for k in np.flatnonzero(on):
            t = int(v.panel.time[k + 960])
            left = min(6, (b - t) // HOUR)
            amount = signals[t]
            assert 0 < left <= 6 and 1 / 6 - 1.0e-9 <= amount <= 0.5 + 1.0e-9
            while known and known[0][0] < t - 720 * HOUR:
                known.popleft()
            assert not known or known[-1][0] < t
            avg = math.fsum(s for _, s in known) / len(known) if known else DEFAULT
            stale = signals.get(t - 168 * HOUR, DEFAULT)
            crossed = other.get(t, DEFAULT) if other is not None else None
            active[t] = [DEFAULT, amount, 0.375, mean_weight, stale, avg, amount, mean_weight, crossed]
            flags.append(
                [
                    t,
                    left,
                    amount,
                    mean_weight,
                    stale,
                    avg,
                    len(known),
                    int(t - 168 * HOUR in signals),
                    crossed,
                    int(t in other) if other is not None else None,
                ]
            )
            known.append((t, amount))
    assert len(active) == len(signals)
    weight = math.fsum(r[1] * r[2] for r in flags) / sum(r[1] for r in flags)
    assert abs(weight - mean_weight) < 1e-8
    return active, flags


def schedules(arms, values, code):
    if code == 0:
        return arms[0]
    result = []
    for reg, rel in zip(arms[2], arms[3], strict=True):
        a, b, v, left, on = reg
        right = rel[3]
        assert np.array_equal(on, rel[4])
        indices = np.flatnonzero(on) + 958
        share = np.array([values[int(v.panel.time[i + 2])][code] for i in indices])
        weights = left.copy()
        weights[indices] = left[indices] * share[:, None] + right[indices] * (1.0 - share[:, None])
        assert np.all(np.abs(weights[indices]).sum(1) <= 1.000001) and np.all(
            abs(weights[indices]) <= 0.250001
        )
        result.append((a, b, v, weights, on))
    return result


def measure(path, origin, lag, model, quote, amount):
    rule = dict(model, capital=amount)
    value, positions, execution = run_path(path, origin, lag, rule, quote)
    metrics, net = result(value)
    hourly = value["table"]
    units = float(np.mean(abs(hourly[:, 8])))
    traded = math.fsum(abs(r[2] * r[3]) for r in execution.records)
    return [*metrics, units, traded, float(net.std(ddof=1)), amount], net


def align(paths, readings, origin, lag, model, quotes):
    results = {}
    for source, item in [(1, 6), (3, 7)]:
        results[item] = readings[source]
    volumes = {idx: v[0][6] for idx, v in results.items()}
    adjust = max(volumes, key=volumes.get)
    goal = min(volumes.values())
    actual = max(volumes.values())
    assert actual >= goal > 0
    left, right = 0.0, SIZE
    test = SIZE * goal / actual
    distance = actual - goal
    sequence = []
    for k in range(SPEC["limit"]):
        if distance <= SPEC["adjust"] * goal:
            break
        assert 0.0 < test <= SIZE
        outcome = measure(paths[1 if adjust == 6 else 3], origin, lag, model, quotes, test)
        score = outcome[0][6]
        err = abs(score - goal)
        sequence.append([k, adjust, test, goal, score, err / goal])
        if err < distance:
            results[adjust] = outcome
            distance = err
        if score > goal:
            right = test
        else:
            left = test
        test = (left + right) * 0.5
    assert all(d[0][-1] <= SIZE for d in results.values())
    gap = abs(results[6][0][6] - results[7][0][6]) / goal
    return results, sequence, gap
