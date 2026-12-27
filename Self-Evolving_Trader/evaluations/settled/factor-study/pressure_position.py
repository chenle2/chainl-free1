from __future__ import annotations
import sys
import numpy as np
from pressure_short import short_month
from pressure_factors import signals, tilt
from pressure_batch import experiment
from sim.group_ledger import read
from pressure_audit import HOME

KEY = "beaa9c1bb1592de09010fb197e9c326db5750b79282d3a0560d0316a4a0b3271"
CHANGES = read(HOME / "position-04.json")["design"]["参数"]


def overlap(z):
    first = z[13]
    second = z[15]
    third = -z[14]
    joint = (first + second + third) / 3.0
    return np.stack(
        (
            first,
            second,
            third,
            joint,
            joint + z[5],
            joint - z[17],
            joint + z[5] - z[17],
            joint + z[21] - z[17],
        )
    )


def by_side(w, z, side, level):
    new = tilt(w, z, level)
    if side == "双侧":
        return new
    assert side in ("多头", "空头")
    return np.where(w > 0 if side == "多头" else w < 0, new, w)


def variants(w, series):
    base = short_month(w)
    target = base[15]
    z = signals(series, len(w))
    output = [w, target, base[12], tilt(target, z[13], 0.5), tilt(target, -z[17], 0.5)]
    factor = overlap(z)
    for ix, direction, value, label in CHANGES:
        model = by_side(target, factor[ix], direction, value)
        assert np.all(model * target >= 0.0)
        output.append(model)
    return np.stack(output)


def propose(data):
    pieces = []
    for i, (a, b) in enumerate(data.spans):
        original = data.targets[a:b, 0]
        rows = variants(original, data.series[i])
        if i in (0, 11):
            np.testing.assert_allclose(
                rows[:, :191], variants(original[:191], data.series[i, : 958 + 191]), atol=1.0e-8, rtol=0.0
            )
        pieces.append(rows)
    return np.concatenate(pieces, axis=1)


if __name__ == "__main__":
    experiment("position-04", __file__, KEY, propose, None, {0: 0}, int(sys.argv[1]))
