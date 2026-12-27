from __future__ import annotations
import sys
import numpy as np
from pressure_batch import experiment
from sim.group_ledger import read
from pressure_audit import HOME
from pressure_spreads import tables
from pressure_imbalance import calculate
from pressure_factors import signals, tilt
from pressure_short import short_month
from pressure_position import overlap, by_side
from pressure_risk import risk_data, protect
from pressure_flow import settled, settings as parent

KEY = "142dfc9fa58d320ec0b404795d495db24b572347e9636d3e25206c6c03af9d1d"
CHOICES = read(HOME / "stability-15.json")["design"]["参数"]


def policies(raw, series, spot):
    roots = settled(raw, series)
    steady = short_month(raw)[15]
    features = signals(series, len(raw))
    signals_now = overlap(features)
    z = signals_now[3]
    trend = features[5]
    vol = features[17]
    flag = risk_data(series, len(raw), raw)[1]
    weighted = tilt(steady, 0.5 * z + 0.75 * trend - 0.25 * vol, 1.0)
    lower = protect(weighted, flag, "仅多头", 0.5, True)
    consensus = by_side(steady, z, "多头", 0.25)
    signal = calculate(series, spot, len(raw))
    elevated = by_side(lower, -signal[7], "多头", 0.375)
    smooth = by_side(lower, -signal[7], "多头", 0.125)
    both = tilt(roots[2], -signal[6], 0.125)
    return roots, [steady, consensus, roots[2]], [elevated, smooth, both]


def propose(data):
    spot = tables(data)[2]
    parts = []
    for i, (a, b) in enumerate(data.spans):
        prior, stable, tilted = policies(data.targets[a:b, 0], data.series[i], spot[i])
        out = list(prior)
        for j, k, ratio, threshold in CHOICES:
            v = (1.0 - ratio) * stable[j] + ratio * tilted[k]
            out.append(v)
        parts.append(np.stack(out))
    return np.concatenate(parts, axis=1)


def settings(data, phase, idx, w, scheduled):
    if idx < 4:
        return parent(data, phase, idx, w, scheduled)
    return w, scheduled, dict(threshold=CHOICES[idx - 4][-1])


if __name__ == "__main__":
    experiment("stability-15", __file__, KEY, propose, settings, {0: 0}, int(sys.argv[1]))
