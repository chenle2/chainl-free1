from __future__ import annotations
from pathlib import Path
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from pressure_audit import tab
from pilot_inference import evidence
from pilot_reentry_cohorts import DEST, KEY, PRIOR


def load(p, filename):
    proof = read(p / "proof.json")
    assert all(digest(p / f) == h for f, h in proof["files"].items())
    return tab(p / (filename + ".csv"))


def main():
    assets = load(DEST, "accounts")
    ref = load(PRIOR, "profiles")
    control = ref[ref.起始年 == 2023].reset_index(drop=True)
    check = assets[assets.四年 == 1].reset_index(drop=True)
    with np.load(PRIOR / "traces.npz", allow_pickle=False) as z:
        raw = z["days"].reshape(-1, 1454)
    np.testing.assert_allclose(control.净收益, raw.sum(1), rtol=0.0, atol=1.0e-6)
    with np.load(DEST / "returns.npz", allow_pickle=False) as z:
        independent = z["days"]
        np.testing.assert_allclose(z["keys"], check.iloc[:, :8])
    np.testing.assert_allclose(
        check.净增量, np.diff(independent.sum(2), axis=1).ravel(), rtol=0.0, atol=1.0e-6
    )
    jobs = {}
    for i, r in control.iterrows():
        if r.动作 == 0:
            jobs[tuple(r[x] for x in ["上限", "剔除", "入场", "高费", "等待", "递补"])] = i
    vectors = []
    records = []
    for i, r in control.iterrows():
        if r.动作 == 0:
            continue
        prefix = [r[x] for x in ["上限", "剔除", "入场", "高费", "等待", "递补"]]
        delta = raw[i] - raw[jobs[tuple(prefix)]]
        vectors.append(delta)
        records.append([134, *prefix, r.动作, r.窗口])
    for i, r in check.iterrows():
        vectors.append(independent[i, 1] - independent[i, 0])
        records.append([135, r.规模, 0, r.入场, r.高费, r.退出, r.递补, 4, 1])
    before = np.asarray(vectors)
    keys, inverse = np.unique(before.round(10), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    assert np.allclose(before, keys[inverse], atol=1.0e-8, rtol=0.0)
    keep = np.flatnonzero(abs(keys).max(1) > 1.0e-8)
    lookup = dict(zip(keep, range(len(keep)), strict=True))
    table, cols, thresholds = evidence(keys[keep].T)
    rows = []
    for config, ix in zip(records, inverse, strict=True):
        if ix not in lookup:
            continue
        rows.append([*config, lookup[ix], *table[lookup[ix]]])
    f = DEST / "paired-correction.csv"
    write_csv(f, "批次 倍数 剔除 入场 高费 延迟 递补 规则 窗口 序号".split() + cols, rows)
    frozen(
        DEST / "inference.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            original=[digest(p / "proof.json") for p in (DEST, PRIOR)],
            results=digest(f),
            count=len(records),
            unique=len(keep),
            thresholds=thresholds,
        ),
    )
    print("联合复核", len(records), len(keep), len(rows))


if __name__ == "__main__":
    main()
