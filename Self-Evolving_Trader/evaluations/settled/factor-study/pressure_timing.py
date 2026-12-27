from __future__ import annotations
import sys
import numpy as np
from pressure_short import short_month
from pressure_factors import signals, tilt
from pressure_position import overlap
from pressure_batch import experiment
from sim.group_ledger import read
from pressure_audit import HOME

KEY = "9854285bc723ef0848994144586a6203cf5e53439e20bd6cb04e30487d9d2c0f"
CHANGES = read(HOME / "timing-06.json")["design"]["参数"]


def base(w, series):
    stable = short_month(w)[15]
    factors = overlap(signals(series, len(w)))
    return np.stack((w, tilt(stable, factors[6], 0.5), tilt(stable, factors[3], 0.5), stable))


def propose(data):
    source = np.concatenate(
        [base(data.targets[a:b, 0], data.series[t]) for t, (a, b) in enumerate(data.spans)], axis=1
    )
    order = [*range(4), *[v[0] for v in CHANGES]]
    return source[order]


def timing(data, phase, idx, w, scheduled):
    if idx < 4:
        return w, scheduled, {}
    _, spacing, threshold = CHANGES[idx - 4]
    clock = np.zeros_like(scheduled)
    for a, b in data.spans:
        clock[a + phase : b : spacing] = True
    if spacing == 6:
        np.testing.assert_array_equal(clock, scheduled)
    assert clock.sum() == len(data.clock) // spacing - (phase // spacing) * 12
    return w, clock, dict(threshold=threshold)


if __name__ == "__main__":
    experiment("timing-06", __file__, KEY, propose, timing, {0: 0}, int(sys.argv[1]))
