from __future__ import annotations
import sys
import numpy as np
from pressure_short import short_month
from pressure_factors import signals, tilt
from pressure_position import overlap
from pressure_batch import experiment
from sim.group_ledger import read
from pressure_audit import HOME

KEY = "1df7d393320bc6a563255729e459acf35d27c929e043da2617e515c236a0c41c"
CHANGES = read(HOME / "portfolio-05.json")["design"]["参数"]


def independent(rank, valid, count):
    assert np.isfinite(rank).all()
    ordered = np.argsort(np.where(valid, rank, -np.inf), axis=1, kind="stable")
    buy = ordered[:, -count:]
    sell = np.argsort(np.where(valid, rank, np.inf), axis=1, kind="stable")[:, :count]
    target = np.zeros_like(rank)
    np.put_along_axis(target, buy, 1.0 / count, axis=1)
    lower = np.zeros_like(rank)
    np.put_along_axis(lower, sell, 1.0 / count, axis=1)
    return target, lower, (valid.sum(1, keepdims=True) >= 2 * count)


def drafts(w, series):
    base = short_month(w)
    target = base[15]
    features = signals(series, len(w))
    joint = overlap(features)[3]
    long_period = features[5]
    vol = features[17]
    carry = features[21]
    primary = tilt(target, joint + long_period - vol, 0.5)
    output = [w, target, primary, tilt(target, joint, 0.5), base[12]]
    scoring = [
        joint,
        joint + long_period,
        carry,
        joint + carry,
        -features[14],
        joint - features[0],
        joint + long_period - vol,
    ]
    past = series[958 : 958 + len(w)]
    live = (past[:, :, 8] > 0.0) & (series[286 : 286 + len(w), :, 8] > 0.0) & (past[:, :, 7] > 0.0)
    eligible = np.isfinite(past[:, :, [11, 12, 13]]).all(2) & live
    longs = np.maximum(primary, 0.0)
    shorts = np.maximum(-primary, 0.0)
    upward = longs.sum(1, keepdims=True)
    downward = shorts.sum(1, keepdims=True)
    same = (upward + downward) * 0.5
    ranks = {}
    for idx, alpha, scope, k in CHANGES:
        if (idx, k) not in ranks:
            ranked = live if idx == 2 else eligible
            pos, neg, ok = independent(scoring[idx], ranked, k)
            if idx == 6:
                neg = independent(joint + long_period + vol, ranked, k)[1]
            ranks[idx, k] = (pos, neg, ok)
        pos, neg, ok = ranks[idx, k]
        if scope == "多空同额":
            proposal = (pos - neg) * same
        elif scope == "保留方向":
            proposal = pos * upward - neg * downward
        elif scope == "仅多头":
            proposal = pos * upward - shorts
        elif scope == "仅空头":
            proposal = longs - neg * downward
        else:
            raise ValueError(scope)
        proposal = np.where(ok, proposal, primary)
        x = (1.0 - alpha) * primary + alpha * proposal
        if scope != "多空同额":
            np.testing.assert_allclose(x.sum(1), primary.sum(1), atol=1.0e-8, rtol=0.0)
        assert (abs(x).sum(1) <= abs(primary).sum(1) + 1.0e-9).all()
        output.append(x)
    return np.stack(output)


def propose(data):
    pieces = []
    for i, (a, b) in enumerate(data.spans):
        original = data.targets[a:b, 0]
        rows = drafts(original, data.series[i])
        if i in (0, 11):
            np.testing.assert_allclose(
                rows[:, :191], drafts(original[:191], data.series[i, : 958 + 191]), atol=1.0e-8, rtol=0.0
            )
        pieces.append(rows)
    return np.concatenate(pieces, axis=1)


if __name__ == "__main__":
    experiment("portfolio-05", __file__, KEY, propose, None, {0: 0}, int(sys.argv[1]))
