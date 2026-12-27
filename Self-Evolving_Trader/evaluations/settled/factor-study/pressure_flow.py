from __future__ import annotations
import sys
import numpy as np
from sim.position_signals import standardized
from pressure_batch import experiment
from pressure_timing import base
from pressure_risk import risk_data, protect
from pressure_factors import tilt

KEY = "220eb5af98b4df4633938b483747c135df195516ad7e60be24b77f35d8d8f262"


def settled(w, series):
    anchors = base(w, series)
    inflation = risk_data(series, len(w), anchors[1])[1]
    best = protect(anchors[1], inflation, "仅多头", 0.5, True)
    return np.stack([w, anchors[1], best, anchors[2]])


def factors(raw, n):
    end = np.arange(958, n + 958)
    past = raw[: 958 + n]
    valid = (past[end, :, 8] > 0) & (past[end - 168, :, 8] > 0)
    price = np.log(past[:, :, 3])
    volume = past[:, :, 4]
    delta = 2.0 * past[:, :, 5] - volume
    interest = past[:, :, 9]
    positions = past[:, :, 12]
    accounts = past[:, :, 13]
    funding = past[:, :, 6] / past[:, :, 0]
    rtn = np.diff(price, axis=0, prepend=price[:1])

    def period(x, h):
        c = np.cumsum(x, 0)
        return c[end] - c[end - h]

    def centered(x):
        return np.clip(standardized(np.where(valid, x, np.nan)), -2.0, 2.0)

    def diff(x, h):
        return x[end] - x[end - h]

    def balance(h):
        return period(delta, h) / np.maximum(period(volume, h), 1.0e-9)

    short, daily, medium = [balance(h) for h in (6, 24, 72)]
    u = diff(interest, 24)
    inc = np.clip(u / 0.10, 0.0, 2.0)
    dec = np.clip(-u / 0.10, 0.0, 2.0)
    p = diff(price, 24)
    vol = period(volume, 24)
    burst = np.maximum(0.0, np.log((vol + 1.0) / (period(volume, 168) / 7.0 + 1.0)))
    gap = positions - accounts
    weakness = price[end] - period(price, 24) / 24
    before = period(rtn * rtn, 168) - period(rtn * rtn, 24)
    stuff = [
        short,
        daily,
        medium,
        centered(daily) - centered(p),
        inc * np.sign(p),
        inc * daily,
        inc * np.maximum(-weakness, 0.0),
        dec * np.maximum(-daily, 0.0),
        short - daily,
        period(funding, 24) * daily,
        diff(gap, 24) * daily,
        accounts[end] * np.maximum(-weakness, 0.0),
        -burst * p,
        burst * u,
        short * np.sign(-positions[end]),
        u / np.maximum(np.sqrt(np.maximum(before, 0.0)), 1.0e-3),
        period(delta**2, 24) / np.maximum(vol**2, 1.0e-9),
    ]
    return np.stack([centered(z) for z in stuff])


def propose(data):
    outputs = []
    for ix, (a, b) in enumerate(data.spans):
        series = data.series[ix]
        original = data.targets[a:b, 0]
        prior = settled(original, series)
        changed = list(prior)
        feature = factors(series, b - a)
        if ix in (0, 5, 11):
            np.testing.assert_allclose(feature[:, :162], factors(series[: 958 + 162], 162), rtol=0, atol=1e-8)
        for z in feature:
            changed.extend([tilt(prior[2], z, level) for level in (0.25, -0.25)])
        outputs.append(np.stack(changed))
    return np.concatenate(outputs, axis=1)


def settings(data, phase, idx, w, scheduled):
    return w, scheduled, dict(threshold=0.005 if idx == 0 else 0.01 if idx == 3 else 0.02)


if __name__ == "__main__":
    experiment("flow-09", __file__, KEY, propose, settings, {0: 0}, int(sys.argv[1]))
