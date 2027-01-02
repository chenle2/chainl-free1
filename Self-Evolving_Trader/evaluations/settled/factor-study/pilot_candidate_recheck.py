from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_bounded_exits import (
    CHANGE,
    HEAD,
    KEYS,
    PARAMS,
    assemble,
    compare,
    run,
)
from pilot_risk_stability import OUTPUT as PRIOR
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "candidate-recheck-249"
PLAN = OUTPUT.with_suffix(".json")
KEY = "8c306ceb3d370b536784600269ca4cfbf3603e66c0850446fe0770cd5ceabf29"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/bounded_exits.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        saved = read(proof)
        require(
            all(saved[k] == v for k, v in check.items())
            and all(digest(OUTPUT / k) == v for k, v in saved["files"].items()),
            "实验结果已变化",
        )
        return None
    return check


def linear_history(job):
    daily, windows, examples = run(job)
    return daily, windows, examples if job[0] in [0, *SPEC["主项"]] else {}


def recent(ids):
    from pilot_forward_calendar import OUTPUT, build_market, reference, run_fresh

    changes, _names = build_market()
    require(not changes, "未对齐交易单位")
    reference()
    rows = []
    samples = {}
    with np.load(OUTPUT / "days.npz", allow_pickle=False) as archive:
        for e in SPEC["环境"]:
            for begin, n in ((0, 8), (5, 3)):
                baseline, check, original = run_fresh(1, 0, e, begin, n)
                np.testing.assert_array_equal(archive[f"1-{e}-0-{n}"], check)
                for i in ids:
                    result, days, trades = run_fresh(1, i, e, begin, n)
                    diff = compare(baseline[3:], result[3:])
                    changed = not np.array_equal(trades[:, :7], original[:, :7])
                    if not changed:
                        require(abs(diff[0]) < 1e-6, "相同交易出现增量")
                    rows.append([i, e, n, int(changed), *result, *diff])
                    if n == 3:
                        samples[f"{i}-{e}"] = days
    return rows, samples


def main(workers):
    start = time.monotonic()
    meta = verified()
    if meta is None:
        return
    flags = tab(PRIOR / "checks.csv")
    selected = flags.loc[flags.核心增收 == 4, "编号"].to_list()
    require(
        len(selected) == SPEC["候选数量"]
        and flags.loc[flags.七项通过 == 4, "编号"].to_list() == SPEC["主项"],
        "筛选名单与登记不同",
    )
    ids = [0, *selected]
    expected = {
        (r.编号, r.环境, r.起始月): r
        for r in tab(PRIOR / "results.csv").itertuples()
        if not r.名单 and not r.剔除
    }
    ctx = get_context("fork")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as separate:
        independent = separate.submit(recent, ids)
        assemble()
        jobs = [(i, e, 0, 0) for i in ids for e in SPEC["环境"]]
        linear_history(jobs[0])
        ready = time.monotonic()
        print("准备完毕", len(jobs), ready - start, flush=True)
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            results = list(pool.map(linear_history, jobs))
        latest, holdout = independent.result()
    control = {}
    rows = []
    windows = []
    samples = {}
    ix = len(KEYS) + len(PARAMS)
    for (i, e, _, _), (values, other, examples) in zip(jobs, results, strict=True):
        for row in values:
            label = row[4]
            if not i:
                control[e, label] = row[ix:]
            if (i, e, label) in expected:
                old = expected[i, e, label]
                require(
                    old.状态 == row[ix]
                    and abs(row[ix + 4] - old.已结余额) < 1e-6
                    and row[ix + 20] == old.连续,
                    "结算不能复现",
                )
            rows.append([*row, *compare(control[e, label], row[ix:])])
        windows.extend(other)
        for label, (days, orders) in examples.items():
            samples[f"{i}-{e}-{label}"] = days
    tables = [
        ("accounts.csv", KEYS + PARAMS + HEAD + CHANGE, rows),
        ("windows.csv", KEYS[:4] + ["起点"] + HEAD, windows),
        (
            "new.csv",
            ["编号", "环境", "跨度", "成交变化", "完整方案", "暂停天数", "预警时点"] + HEAD + CHANGE,
            latest,
        ),
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for file, header, batch in tables:
        require(all(len(r) == len(header) for r in batch), "结果列不匹配")
        write_csv(OUTPUT / file, header, batch)
    np.savez_compressed(OUTPUT / "samples.npz", **samples)
    np.savez_compressed(OUTPUT / "new.npz", **holdout)
    files = {
        k: digest(OUTPUT / k) for k in ("accounts.csv", "windows.csv", "new.csv", "samples.npz", "new.npz")
    }
    frozen(
        OUTPUT / "proof.json",
        {
            **meta,
            "files": files,
            "n": len(ids),
            "windows": len(windows),
            "paths": len(rows),
            "passed": sum(r[26] for r in windows),
            "full": sum(r[ix + 21] for r in rows),
            "prep": ready - start,
            "elapsed": time.monotonic() - start,
        },
    )
    print("复核通过", len(rows), len(windows), len(latest), time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
