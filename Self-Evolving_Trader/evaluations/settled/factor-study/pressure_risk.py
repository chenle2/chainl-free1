from __future__ import annotations
import sys
import numpy as np
from pressure_short import exact
from pressure_timing import base
from pressure_batch import experiment
from sim.group_ledger import read
from pressure_audit import HOME

KEY = "4e2438f3687ac60e811e647916c340cf1ebf0ffbdd1170a2f55b40c704ff4b5c"
CHANGES = read(HOME / "risk-07.json")["design"]["参数"]


def risk_data(raw, n, w):
    end = np.arange(958, n + 958)
    data = raw[: 958 + n]
    log = np.log(data[:, :, 3])
    returns = np.diff(log, axis=0, prepend=log[:1])
    recent = np.cumsum(returns**2, axis=0)
    usd = np.cumsum(data[:, :, 4] * data[:, :, 3], axis=0)
    sigma = np.sqrt(np.maximum(0.0, (recent[end] - recent[end - 72]) / 72))
    slow = np.sqrt(np.maximum(0.0, (recent[end - 24] - recent[end - 192]) / 168))
    ret6 = log[end] - log[end - 6]
    ret24 = log[end] - log[end - 24]
    ret48 = log[end] - log[end - 48]
    peak = np.lib.stride_tricks.sliding_window_view(log, 72, axis=0)[end - 71].max(2)
    sudden = (ret24 > np.maximum(0.20, 3.0 * slow * np.sqrt(24))) | (
        ret6 > np.maximum(0.12, 3.0 * slow * np.sqrt(6))
    )
    caught = ((ret6 * np.sign(w)) < -0.05) & (np.abs(ret24) > 0.1)
    volume = usd[end] - usd[end - 6]
    typical = (usd[end - 6] - usd[end - 174]) / 28
    burst = (volume > typical * 4) & (np.abs(ret6) > 0.06)
    fall = (peak - log[end] > 0.15) & (ret6 < -0.04)
    active = (ret48 > 0.3) & (ret24 > 0.06) & (ret48 - ret24 > 0.06)
    return [
        sigma > 0.04,
        sudden,
        caught,
        np.clip(1.0 - 0.02 / np.maximum(sigma, 0.02), 0.0, 1.0),
        fall,
        burst,
        active,
    ]


def protect(w, warn, side, residual, preserve):
    active = np.where(w > 0.0, side != "仅空头", side != "仅多头")
    x = w * (1.0 - (1.0 - residual) * active * warn)
    if preserve:
        for sign in (1.0, -1.0):
            half = sign * w
            allowed = (half > 0.0) & (~(active & (warn > 0.0)))
            shares = np.where(allowed, half, 0.0)
            need = np.maximum(half, 0.0).sum(1, keepdims=True)
            taken = np.where(~allowed, np.maximum(sign * x, 0.0), 0.0).sum(1, keepdims=True)
            cash = np.minimum(np.maximum(0.0, need - taken), 0.25 * allowed.sum(1, keepdims=True))
            updated = exact(shares, cash, shares)
            x = np.where(allowed, sign * updated, x)
    assert (w * x >= 0.0).all() and (abs(x).sum(1) <= abs(w).sum(1) + 1.0e-7).all()
    return x


def propose(data):
    by_month = []
    for ix, (left, right) in enumerate(data.spans):
        original = data.targets[left:right, 0]
        series = data.series[ix]
        tests = base(original, series)
        target = tests[1]
        risks = risk_data(series, len(target), target)
        if ix == 0:
            np.testing.assert_allclose(
                np.stack(risks)[:, :243],
                np.stack(risk_data(series[: 958 + 243], 243, target[:243])),
                atol=1.0e-8,
                rtol=0.0,
            )
        out = list(tests)
        for rule, side, size, action in CHANGES:
            out.append(protect(target, risks[rule], side, size, action == "原额"))
        by_month.append(np.stack(out))
    return np.concatenate(by_month, axis=1)


def settings(data, phase, idx, w, scheduled):
    threshold = (0.005, 0.02, 0.01, 0.005)[idx] if idx < 4 else 0.02
    return w, scheduled, dict(threshold=threshold)


if __name__ == "__main__":
    experiment("risk-07", __file__, KEY, propose, settings, {0: 0}, int(sys.argv[1]))
