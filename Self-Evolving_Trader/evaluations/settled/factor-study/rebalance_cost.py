from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from sim.group_ledger import read
from sim.regime_observation import digest
from matched_fills import Shortfall
from paired_engine import history, config, planned, run, store, GROUPS
from family_review import CASES, ROOT

HOME = ROOT / "rebalance-floor"
PLAN = "2d0a0081565269e2ab3efa64e3427fb029c4a850a73a558249b9efc751a7a619"
THRESHOLDS = (0.005, 0.01, 0.0, 0.02, 0.04)


def batch(job):
    y, o, tier = job
    source = history(y, o, tier, GROUPS[:3])
    records = []
    errors = []
    assets = []
    monthly = []
    hourly = []
    data = source.proposal
    for i, uid in enumerate(GROUPS[:3]):
        original = config(uid, tier)
        for phase in range(6):
            schedule = planned(source.months, phase, data["targets"][:, i], data["seen"][:, i])
            for lag in (0, 60, 180) if tier == "regular" else (180, 600):
                expected, count, spent, _ = source.reference[uid, phase, lag]
                for level in THRESHOLDS:
                    key = [y, o, tier, uid, phase, lag, int(10000 * level)]
                    try:
                        stats, net, coins, fees = run(source, schedule, dict(original, threshold=level), lag)
                    except Shortfall as e:
                        errors.append([*key, str(e)])
                        continue
                    if level == 0.005:
                        np.testing.assert_allclose(expected, net, atol=1.0e-6, rtol=0)
                        assert count == stats[10] and abs(spent - stats[7]) < 1.0e-6
                    records.append([*key, *stats])
                    assets.extend([*key, s, v] for s, v in coins.items())
                    monthly.extend([*key, *f] for f in fees)
                    hourly.append(net)
            if phase % 2:
                print(job, uid, phase, len(records), len(errors), flush=True)
    assert len(records) + len(errors) == (270 if tier == "regular" else 180)
    store(
        HOME / f"{tier}-{y}-{o}",
        source,
        PLAN,
        Path(__file__),
        "年 剔除LAB 情景 账户 起点 延迟 基点",
        records,
        errors,
        assets,
        hourly,
        monthly,
    )
    return y, o, tier, len(records), len(errors)


def main(workers):
    f = ROOT / "rebalance-floor.json"
    assert digest(f) == PLAN and all(digest(ROOT / k) == v for k, v in read(f)["sources"].items())
    assert read(f)["participants"] == list(GROUPS[:3])
    tasks = [(y, o, tier) for y, o in CASES for tier in ("regular", "pressure")]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(batch, tasks)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
