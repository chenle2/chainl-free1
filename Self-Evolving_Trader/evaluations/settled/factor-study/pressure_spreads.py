from __future__ import annotations
import sys
import numpy as np
from sim.position_signals import standardized
from sim.group_ledger import read
from sim.regime_observation import digest
from pressure_audit import HOME
from pressure_batch import experiment
from pressure_flow import settled, settings
from pressure_factors import tilt

KEY = "4f4dff11e702dc7e5b1a70cc336c61ebc97f1fd687108baac180f20407f1027b"


def tables(data):
    year = 2023 + sum(data.clock[0] >= when for when in (1704067200, 1735689600, 1767225600))
    outputs = []
    for category in ("premium/daily-match", "index/daily-match", "spot/clean"):
        src = HOME / "external" / category
        record = read(src / "proof.json")
        for omit in (0, 1) if year == 2026 else (0,):
            file = src / f"{year}-{omit}.npz"
            assert digest(file) == record["files"][file.name]
            with np.load(file, allow_pickle=False) as obj:
                assert np.array_equal(obj["clock"], data.clock) and np.array_equal(obj["spans"], data.spans)
                if np.array_equal(obj["symbols"], data.symbols[data.spans[:, 0]]):
                    outputs.append(obj["values"])
                    break
        else:
            raise ValueError("补充数据和当月合约池不符")
    return outputs


def features(series, extra, n):
    current = np.arange(168, n + 168)
    premium, spot_index, spot = [f[: n + 168] for f in extra]
    past = series[790 : 958 + n]
    valid = past[current, :, 8] > 0.0
    distance = np.log(past[:, :, 3] / spot_index[:, :, 3])
    contract = np.log(past[:, :, 3] / spot[:, :, 3])
    prem = premium[:, :, 3]

    def diff(x, h):
        return x[current] - x[current - h]

    def sums(x, h):
        cumulative = np.cumsum(np.where(np.isfinite(x), x, 0.0), 0)
        records = np.cumsum(np.isfinite(x), 0)
        complete = records[current] - records[current - h] == h
        return np.where(complete, cumulative[current] - cumulative[current - h], np.nan)

    def standardized_values(z):
        ok = np.isfinite(z) & valid
        useful = ok & (2 * ok.sum(1) >= valid.sum(1))[:, None]
        return np.clip(standardized(np.where(useful, z, np.nan)), -2, 2)

    def direction(v, b, h):
        return sums(2 * b - v, h) / np.maximum(sums(v, h), 1.0e-10)

    s6, s24, s72 = [direction(spot[:, :, 4], spot[:, :, 5], h) for h in (6, 24, 72)]
    p6, p24, p72 = [direction(past[:, :, 4], past[:, :, 5], h) for h in (6, 24, 72)]
    level = sums(prem, 24) / 24.0
    high = sums(np.where(np.isfinite(prem), prem > 0.0, np.nan), 24)
    excess = np.maximum(0.0, diff(past[:, :, 9], 24))
    pressure = standardized_values(p24) - standardized_values(s24)
    trend = diff(np.log(spot[:, :, 3]), 24)
    vals = [
        distance[current],
        sums(distance, 24) / 24,
        sums(distance, 168) / 168,
        diff(distance, 6),
        distance[current] - sums(distance, 24) / 24,
        prem[current],
        level,
        sums(prem, 168) / 168,
        prem[current] - level,
        high,
        contract[current],
        s6,
        s24,
        s72,
        s6 - p6,
        s24 - p24,
        s72 - p72,
        np.log((1.0 + sums(spot[:, :, 4], 24)) / (1.0 + sums(spot[:, :, 4], 168) / 7.0)),
        excess * distance[current],
        standardized_values(s24) - standardized_values(distance[current]),
        np.where(np.isfinite(s24), pressure * (s24 * p24 < 0), np.nan),
        trend,
        p24,
        level - sums(prem, 168) / 168,
        p24 * diff(distance, 24),
        np.where(np.isfinite(s24), np.maximum(p24, 0.0) * (s24 <= 0.0), np.nan),
    ]
    return np.stack([standardized_values(q) for q in vals])


def propose(data):
    full = tables(data)
    batches = []
    for i, (left, right) in enumerate(data.spans):
        n = right - left
        series = data.series[i]
        current = data.targets[left:right, 0]
        baselines = settled(current, series)
        check = [q[i] for q in full]
        z = features(series, check, n)
        if i in (0, 5, 11):
            np.testing.assert_allclose(
                z[:, :178], features(series[:1136], [q[:346] for q in check], 178), atol=1e-8, rtol=0
            )
        output = list(baselines)
        for score in z:
            output.extend(tilt(baselines[2], score, r) for r in (0.25, -0.25))
        batches.append(np.stack(output))
    return np.concatenate(batches, axis=1)


if __name__ == "__main__":
    experiment("basis-11", __file__, KEY, propose, settings, {0: 0}, int(sys.argv[1]))
