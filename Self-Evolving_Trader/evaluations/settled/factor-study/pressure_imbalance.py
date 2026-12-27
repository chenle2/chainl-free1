from __future__ import annotations
import sys
import numpy as np
from pressure_audit import HOME
from sim.group_ledger import read
from sim.position_signals import standardized
from pressure_flow import settled, settings
from pressure_position import by_side
from pressure_batch import experiment
from pressure_spreads import tables, features

KEY = "79e56cd80d8081709ee1fd8070fd19572497fdbde4eb570a848a1e82245241fa"
TRIAL = read(HOME / "spot-12.json")["design"]["参数"]


def calculate(series, spot, n):
    ready = series[790 : n + 958]
    w = spot[: n + 168]
    idx = np.arange(168, n + 168)
    legitimate = ready[idx, :, 8] > 0.0

    def smooth(values, span):
        available = np.isfinite(values)
        prev = np.cumsum(np.where(available, values, 0.0), axis=0)
        cnt = np.cumsum(available, axis=0)
        audit = cnt[idx] - cnt[idx - span] == span
        return np.where(audit, prev[idx] - prev[idx - span], np.nan)

    def ratio(values, first, last):
        return np.log((1.0 + smooth(values, first)) / (1.0 + smooth(values, last) / (last / first)))

    def score(values):
        active = np.isfinite(values) & legitimate
        valid = active & (2 * active.sum(1) >= legitimate.sum(1))[:, None]
        return np.clip(standardized(np.where(valid, values, np.nan)), -2.0, 2.0)

    current = ratio(w[:, :, 4], 24, 168)
    future = ratio(ready[:, :, 4] * ready[:, :, 3], 24, 168)
    high = ready[idx, :, 3] > ready[idx - 24, :, 3]
    extra = np.where(np.isfinite(current), np.maximum(current, 0.0) * np.maximum(future, 0.0), np.nan)
    return np.stack(
        [
            score(z)
            for z in (
                current,
                ratio(w[:, :, 4], 6, 72),
                current - future,
                future,
                current * high,
                current * (~high),
                extra,
                ratio(w[:, :, 4], 72, 168),
            )
        ]
    )


def propose(data):
    extra = tables(data)
    matrix = []
    for k, (a, b) in enumerate(data.spans):
        state = data.series[k]
        rows = list(settled(data.targets[a:b, 0], state))
        factors = calculate(state, extra[2][k], b - a)
        original = features(state, [x[k] for x in extra], b - a)[17]
        np.testing.assert_allclose(original, factors[0], rtol=0.0, atol=1e-8)
        for col, side, extent in TRIAL:
            rows.append(by_side(rows[2], -factors[col], side.removeprefix("仅"), extent))
        matrix.append(np.stack(rows))
    return np.concatenate(matrix, axis=1)


if __name__ == "__main__":
    experiment("spot-12", __file__, KEY, propose, settings, {0: 0}, int(sys.argv[1]))
