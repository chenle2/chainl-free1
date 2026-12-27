from pathlib import Path
import sys
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from family_review import ROOT, SOURCE, CASES, validated
from paired_engine import history, config, planned, run, store
from matched_fills import Shortfall
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from slow_review import LABEL, PLAN, HOME

POLICY = "f2eaf7ee4c259f571ed963853c7229a614b2eef468137bde865cfb2f72dfc8a3"
TARGET = ROOT / "slow-average"
NAMES = ("原时点", "等权平均", "保留原时点一半")


def bundle(root, y, o, engine, rule, base):
    snapshots = []
    stamps = []
    checks = []
    for part in (0, 1):
        folder = root / f"{y}-{o}-{part}"
        saved = read(folder / "verified.json")
        assert saved["method"] == rule and saved["source"] == digest(SOURCE / engine) and saved["failed"] == 0
        assert digest(folder / "weights.npz") == saved["files"]["weights.npz"]
        checks.append(digest(folder / "verified.json"))
        with np.load(folder / "weights.npz", allow_pickle=False) as f:
            x = f["targets"]
            mask = f["live"]
        assert np.isfinite(x).all() and x.shape == (36, 2, mask.shape[1], 20)
        assert abs(x).max() < 0.250001 and abs(x).sum(3).max() <= 1.000001
        for i in range(36):
            assert int(mask[i].sum()) == mask.shape[1] - 12 * ((2 * i + part + base) // 6)
        snapshots.append(x)
        stamps.append(mask)
    table = np.empty((72, *snapshots[0].shape[1:]))
    available = np.empty((72, stamps[0].shape[1]), bool)
    for part in (0, 1):
        table[part::2] = snapshots[part]
        available[part::2] = stamps[part]
    return table, available, checks


def merge(weights, seen, phase, index, shape):
    clock = weights[phase::6, index]
    active = seen[phase::6]
    assert active[0].all() and np.all(np.where(active[:, :, None], 0.0, abs(clock)) < 1.0e-10)
    level = active.sum(0)
    assert level.max() == len(clock) and level.min() == 1
    result = np.zeros(shape, dtype=float)
    baseline = np.zeros(shape, dtype=float)
    result[phase::6] = np.sum(clock, axis=0) / level[:, None]
    baseline[phase::6] = clock[0]
    return baseline, result, (baseline + result) * 0.5


def simulate(job):
    year, o, tier = job
    evidence = history(year, o, tier, LABEL)
    previous, _, paths, failed, proof = validated(year, o, tier)
    assert failed.empty
    key = {
        (r.策略, int(r.复投), int(r.启动), int(r.延迟秒)): (paths[i], int(r.成交笔数), float(r.综合交易成本))
        for i, r in previous[previous.策略.isin(LABEL)].iterrows()
    }
    source, valid, checks = bundle(HOME, year, o, "slow_clock.py", PLAN, 0)
    length = len(evidence.proposal["clock"])
    assert length == source.shape[2] * 6
    records = []
    errors = []
    outcomes = []
    changes = []
    assets = []
    for i, name in enumerate(LABEL):
        template = config(name, tier)
        for phase in range(6):
            versions = merge(source, valid, phase, i, (length, 20))
            if i == 1:
                np.testing.assert_allclose(
                    versions[0][phase::6], evidence.proposal["targets"][phase::6, 0], atol=1.0e-9, rtol=0
                )
            for v, active in enumerate(versions):
                planned_orders = planned(evidence.months, phase, active, np.ones(length, dtype=bool))
                for invest in (0, 1):
                    model = dict(template, reinvest=bool(invest))
                    for lag in (0, 60, 180) if tier == "regular" else (180, 600):
                        prefix = [year, o, tier, name, invest, v, NAMES[v], phase, lag]
                        try:
                            parts, net, coins, fees = run(evidence, planned_orders, model, lag)
                        except Shortfall as fault:
                            errors.append([*prefix, str(fault)])
                            continue
                        if v == 0:
                            result, count, charge = key[name, invest, phase, lag]
                            np.testing.assert_allclose(result, net, atol=1.0e-6, rtol=0)
                            assert count == parts[10] and abs(charge - parts[7]) < 1.0e-6
                        records.append([*prefix, *parts])
                        outcomes.append(net)
                        assets.extend([*prefix, coin, pnl] for coin, pnl in coins.items())
                        changes.extend([*prefix, *r] for r in fees)
            print(job, name, phase, len(records), len(errors), flush=True)
    out = TARGET / f"{tier}-{year}-{o}"
    assert len(records) + len(errors) == (216 if tier == "regular" else 144)
    store(
        out,
        evidence,
        POLICY,
        Path(__file__),
        "年 剔除LAB 情景 策略 复投 方式 方案 起点 延迟",
        records,
        errors,
        assets,
        outcomes,
        changes,
    )
    frozen(
        out / "references.json", dict(clocks=checks, benchmark=proof, ledger=digest(out / "verified.json"))
    )
    return year, o, tier, len(records), len(errors)


def main(n):
    for f, rule in [("slow-average", POLICY), ("slow-schedule", PLAN)]:
        current = ROOT / (f + ".json")
        assert digest(current) == rule and all(
            digest(ROOT / k) == v for k, v in read(current)["sources"].items()
        )
    tasks = [(y, o, tier) for y, o in CASES for tier in ("regular", "pressure")]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(simulate, tasks)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
