from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_cash_rolling import COLS, summary
from pilot_exit_reserve import CACHE, CAL, CONFIGS, HEAD, ROLL, config, prepare
from pilot_exit_reserve import OUTPUT as ORIGINAL
from pilot_leveraged_calendar import one, summarize
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "settled-fraction-182"
PLAN = OUTPUT.with_suffix(".json")
KEY = "133f9f75802302336519936a703c8f8651886e85c7847f174ed9b0ede02370b9"
SPEC = read(PLAN)["design"]
CONTROL = {}
BASE = {}


def run(job):
    env, mm, pair, limit, ban, fraction = job
    cfg = config(env, mm, pair, limit)[0]
    cfg[3] = fraction
    arm = 10 if ban else 0
    records = []
    daily = []
    fixed = job[:-1]
    verify = fraction == 0.5 and fixed in CONTROL
    for alt, label, a, b, scope in CAL:
        flag, fail, ledger, state = one((a, b), alt, arm, cfg, scope)
        result = summarize(CONFIGS[alt][a], ledger, state, flag, fail)
        if verify:
            reference = BASE[(*fixed, alt, label)]
            require(
                reference.状态 == flag
                and reference.达标天数 == result[8]
                and reference.最长连续 == result[9]
                and (flag or abs(reference.结算收益 - result[5]) < 1e-6),
                "对照月份变更",
            )
        records.append([*job, alt, label, *result])
        daily.append(np.pad(ledger, ((0, 31 - len(ledger)), (0, 0)), constant_values=np.nan))
    values = np.empty((len(ROLL), len(COLS)))
    for j, (_, alt, a, b, parts) in enumerate(ROLL):
        flag, fail, ledger, state = one((a, b), alt, arm, cfg, parts)
        values[j] = summary(ledger, flag, fail, state[4])
    if verify:
        np.testing.assert_array_equal(values, CONTROL[fixed])
    return records, np.stack(daily), values


def main(workers):
    started = time.monotonic()
    prior = read(PLAN)["inputs"]
    require(digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in prior.items()), "输入变化")
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__))}
    if proof.exists():
        prev = read(proof)
        require(
            all(prev[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in prev["files"].items()),
            "重复验证不符",
        )
        return
    prepare(prior[str(CACHE / "proof.json")])
    with np.load(ORIGINAL / "windows.npz", allow_pickle=False) as old:
        data = old["grid"]
        np.testing.assert_array_equal(old["starts"], np.asarray([r[:2] for r in ROLL]))
        for i, code in enumerate(old["jobs"]):
            CONTROL[tuple(code)] = data[i]
    for row in tab(ORIGINAL / "months.csv").itertuples():
        BASE[row.环境, row.维护率, row.配置, row.清仓阈值, row.剔除, row.名单, row.月份] = row
    jobs = [
        (e, m, p, t, b, f)
        for e in SPEC["环境"]
        for m in SPEC["维护率"]
        for p in SPEC["配置"]
        for t in SPEC["退出"]
        for b in [0, 1]
        for f in SPEC["复投"]
        if not b or (m == 0.05 and p in SPEC["剔除配置"] and f in SPEC["剔除复投"])
    ]
    run(next(job for job in jobs if job[-1] == 0.5))
    loaded = time.monotonic()
    print("复投规则已核验", len(jobs), loaded - started, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results = list(pool.map(run, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    fields = ["环境", "维护率", "配置", "清仓阈值", "剔除", "复投率", "名单", "月份"] + HEAD
    rows = [row for part, _, _ in results for row in part]
    write_csv(OUTPUT / "months.csv", fields, rows)
    grid = np.stack([v for _, _, v in results])
    np.savez_compressed(
        OUTPUT / "windows.npz", jobs=np.array(jobs), starts=np.array([v[:2] for v in ROLL]), grid=grid
    )
    np.savez_compressed(OUTPUT / "daily.npz", ledger=np.concatenate([v for _, v, _ in results]))
    files = {k: digest(OUTPUT / k) for k in ("months.csv", "windows.npz", "daily.npz")}
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "prep": loaded - started,
            "simulation": time.monotonic() - loaded,
            "jobs": len(jobs),
            "periods": len(ROLL),
            "checked": sum(j[-1] == 0.5 and j[:-1] in CONTROL for j in jobs),
            "passed": int(grid[:, :, -1].sum()),
        },
    )
    print("复投核对", grid.shape, int(grid[:, :, -1].sum()), time.monotonic() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
