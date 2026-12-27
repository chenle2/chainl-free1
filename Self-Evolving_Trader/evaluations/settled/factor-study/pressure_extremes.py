from __future__ import annotations
import sys
import numpy as np
from pressure_risk import risk_data, protect
from pressure_timing import base
from pressure_batch import experiment
from pressure_audit import HOME
from sim.group_ledger import read

KEY = "f3948df0a8943cf7120a92488a8850f10269665a5fcb247bc6841b416ff7284f"
CHANGES = read(HOME / "extremes-08.json")["design"]["参数"]


def states(raw, n):
    end = np.arange(958, n + 958)
    value = np.log(raw[: n + 958, :, 3])
    ret = np.diff(value, axis=0, prepend=value[:1])
    total = np.cumsum(ret**2, axis=0)
    phases = {}
    for h in (6, 24, 72):
        lag = max(24, h)
        std = np.sqrt(np.maximum(0.0, (total[end - lag] - total[end - 168 - lag]) / 168))
        gain = value[end] - value[end - h]
        limit = np.maximum({6: 0.12, 24: 0.20, 72: 0.32}[h], 3.0 * std * np.sqrt(h))
        phases[h] = gain / limit
    return phases


def attempts(w, series):
    prior = base(w, series)
    plain = prior[1]
    signs = states(series, len(w))
    start = risk_data(series, len(w), plain)[1]
    np.testing.assert_array_equal(start, (signs[6] > 1.0) | (signs[24] > 1.0))
    trigger = protect(plain, start, "仅多头", 0.5, True)
    rows = [w, plain, trigger, protect(plain, start, "仅多头", 0.5, False), prior[2]]
    for duration, cut, scope in CHANGES:
        up = np.logical_or.reduce([x > cut for h, x in signs.items() if h <= duration])
        down = np.logical_or.reduce([x < -cut for h, x in signs.items() if h <= duration])
        active = {
            "多头过热": up & (plain > 0.0),
            "空头跌深": down & (plain < 0.0),
            "双侧过度": (up & (plain > 0.0)) | (down & (plain < 0.0)),
            "空头过热": up & (plain < 0.0),
            "多头跌深": down & (plain > 0.0),
        }[scope]
        rows.append(protect(plain, active, "双侧", 0.5, True))
    return np.stack(rows)


def propose(data):
    parts = []
    for i, (a, b) in enumerate(data.spans):
        w = data.targets[a:b, 0]
        raw = data.series[i]
        part = attempts(w, raw)
        if i in (0, 11):
            np.testing.assert_allclose(
                part[:, :158], attempts(w[:158], raw[: 958 + 158]), rtol=0.0, atol=1.0e-9
            )
        parts.append(part)
    return np.concatenate(parts, axis=1)


def settings(data, phase, idx, w, scheduled):
    return w, scheduled, dict(threshold=0.005 if idx == 0 else 0.01 if idx == 4 else 0.02)


if __name__ == "__main__":
    experiment("extremes-08", __file__, KEY, propose, settings, {0: 0}, int(sys.argv[1]))
