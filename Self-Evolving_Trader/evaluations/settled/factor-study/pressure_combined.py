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
from pressure_flow import settled, settings as default_settings

KEY = "16d5812dbd73bc1bc8f365c42b64019b2029681baf13741351bca80560b89d8c"
ARG = read(HOME / "joint-14.json")["design"]["参数"]


def produce(raw, history, spot):
    baseline = settled(raw, history)
    position = short_month(raw)[15]
    z = signals(history, len(raw))
    crowd = overlap(z)[3]
    price = z[5]
    sigma = z[17]
    active = risk_data(history, len(raw), raw)[1]
    flow = calculate(history, spot, len(raw))[7]
    curves = list(baseline)
    cache = {}
    for first, trend, risk, share, _ in ARG:
        key = (first, trend, risk, share)
        if key not in cache:
            values = tilt(position, crowd * first + price * trend - sigma * risk, 1.0)
            base = protect(values, active, "仅多头", 0.5, True)
            proposal = by_side(base, -flow, "多头", share) if share else base
            if first == trend == risk == 0.5 and share == 0:
                np.testing.assert_allclose(base, baseline[2], atol=1.0e-10, rtol=0.0)
            cache[key] = proposal
        curves.append(cache[key])
    return np.stack(curves)


def propose(data):
    spot = tables(data)[2]
    return np.concatenate(
        [produce(data.targets[a:b, 0], data.series[k], spot[k]) for k, (a, b) in enumerate(data.spans)],
        axis=1,
    )


def settings(data, phase, idx, w, scheduled):
    if idx < 4:
        return default_settings(data, phase, idx, w, scheduled)
    return w, scheduled, dict(threshold=ARG[idx - 4][-1])


if __name__ == "__main__":
    experiment("joint-14", __file__, KEY, propose, settings, {0: 0}, int(sys.argv[1]))
