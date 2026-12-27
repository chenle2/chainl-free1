from __future__ import annotations
import sys
import numpy as np
from pressure_batch import experiment
from pressure_audit import HOME
from pressure_flow import settings
from pressure_factors import tilt, signals
from pressure_position import overlap
from pressure_short import short_month
from pressure_risk import risk_data, protect
from sim.group_ledger import read

KEY = "e2b723fadc12b39ccaaab96c7a49440501c51eddf1a90a614eb6b152e8fc9054"
SET = read(HOME / "weights-13.json")["design"]["参数"]


def propose(data):
    blocks = []
    for ix, (a, b) in enumerate(data.spans):
        raw = data.targets[a:b, 0]
        s = data.series[ix]
        steady = short_month(raw)[15]
        factors = signals(s, b - a)
        crowding = overlap(factors)[3]
        trend = factors[5]
        vol = factors[17]
        high = risk_data(s, b - a, raw)[1]

        def limit(w):
            return protect(w, high, "仅多头", 0.5, True)

        combined = tilt(steady, crowding + trend - vol, 0.5)
        current = [raw, combined, limit(combined), tilt(steady, crowding, 0.5)]
        for x, y, z in SET:
            proposal = tilt(steady, crowding * x + trend * y - vol * z, 1.0)
            allocation = limit(proposal)
            if x == y == z == 0.5:
                np.testing.assert_allclose(allocation, current[2], rtol=0, atol=1.0e-10)
            current.append(allocation)
        blocks.append(np.stack(current))
    return np.concatenate(blocks, axis=1)


if __name__ == "__main__":
    experiment("weights-13", __file__, KEY, propose, settings, {0: 0}, int(sys.argv[1]))
