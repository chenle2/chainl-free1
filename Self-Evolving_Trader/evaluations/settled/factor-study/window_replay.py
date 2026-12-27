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
from score_reset import POLICY, NAMES, GROUPS as LABEL, HOME

TARGET = ROOT / "scoring-window"


def bundle(year, o):
    file = HOME / f"{year}-{o}.json"
    m = read(file)
    assert m["plan"] == POLICY and m["source"] == digest(SOURCE / "score_reset.py")
    assert m["upstream"] == digest(SOURCE / "reference_drift.py")
    assert digest(file.with_suffix(".csv")) == m["check"] and digest(file.with_suffix(".npz")) == m["sha"]
    with np.load(file.with_suffix(".npz"), allow_pickle=False) as f:
        positions, times = f["values"], f["clock"]
    assert positions.shape == (5, 2, len(times), 20)
    assert (
        np.isfinite(positions).all()
        and abs(positions).max() <= 0.250001
        and abs(positions).sum(3).max() <= 1.000001
    )
    return positions, times, digest(file)


def simulate(job):
    year, o, tier = job
    evidence = history(year, o, tier, LABEL)
    previous, _, paths, failed, proof = validated(year, o, tier)
    assert failed.empty
    key = {
        (r.策略, int(r.复投), int(r.启动), int(r.延迟秒)): (paths[i], int(r.成交笔数), float(r.综合交易成本))
        for i, r in previous[previous.策略.isin(LABEL)].iterrows()
    }
    source, times, checks = bundle(year, o)
    length = len(evidence.proposal["clock"])
    np.testing.assert_array_equal(times, evidence.proposal["clock"])
    records = []
    errors = []
    outcomes = []
    changes = []
    assets = []
    for i, name in enumerate(LABEL):
        template = config(name, tier)
        for phase in range(6):
            versions = source[:, i]
            if i == 1:
                np.testing.assert_allclose(
                    versions[0][phase::6], evidence.proposal["targets"][phase::6, 0], atol=1.0e-9, rtol=0
                )
            for v, active in enumerate(versions):
                planned_orders = planned(evidence.months, phase, active, np.ones(length, dtype=bool))
                invest = 0
                model = template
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
    assert len(records) + len(errors) == (180 if tier == "regular" else 120)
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
    for f, rule in [("scoring-window", POLICY)]:
        current = ROOT / (f + ".json")
        assert digest(current) == rule and all(
            digest(ROOT / k) == v for k, v in read(current)["sources"].items()
        )
    tasks = [(y, o, tier) for y, o in CASES for tier in ("regular", "pressure")]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(simulate, tasks)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
