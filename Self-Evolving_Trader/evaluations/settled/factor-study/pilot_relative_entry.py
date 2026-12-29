from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_allocation_feedback import fit
from pilot_breadth_exit import YEARS, portion
from pilot_budget_sensitivity import amounts, fields
from pilot_carry_window import checks
from pilot_holding_band import OUTPUT as PRIOR
from pilot_minimum_orders import matched
from pilot_stop_exposure import compare, make_schedules, replay
from pilot_time_coverage import prepare_all, simulation
from pilot_venue_risk import ENVIRONMENT
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.relative_entry import combine_months, observe

OUTPUT = HOME / "relative-entry-160"
PLAN = OUTPUT.with_suffix(".json")
KEY = "6fe19a078de07e5a0c8bef75ba4e2a008565e73244512d2349c2247492742048"
SPEC = read(PLAN)["design"]
HISTORY = {}
KNOWN = {}


def history():
    for row in tab(PRIOR / "profiles.csv").itertuples():
        if row.宽限 == 0:
            KNOWN[row.规模, row.入场, row.高费, row.退出, row.止损距离, row.策略, row.名单] = [
                getattr(row, k) for k in fields()
            ]
    require(len(KNOWN) == 48, "缺少原版")
    prepare_all()
    checks()
    fit()
    for k in YEARS[1:]:
        args = portion(k, 0, 12)
        tape = args[4]
        days, spot = ENVIRONMENT[k]
        periods = []
        for a, b in args[1]:
            values = (tape[a:b, -1, :, 0], tape[a:b, SPEC["盘初分钟"] - 1, :, 0], days[a:b], spot[a:b])
            whole = observe(*values, SPEC["小时"], SPEC["覆盖"])
            n = (b - a) // 2
            prefix = observe(*(v[:n] for v in values), SPEC["小时"], SPEC["覆盖"])
            np.testing.assert_allclose(
                whole.relative[:n], prefix.relative, atol=1e-10, rtol=0, equal_nan=True
            )
            np.testing.assert_array_equal(whole.ready[:n], prefix.ready)
            periods.append(whole)
        HISTORY[k] = combine_months(periods)


def batch(job):
    size, delay, stress, wait, cut, arm = job
    cfg, initial, features = simulation((2.0, delay, stress, wait))
    cfg[5] = cut
    menu = make_schedules(features)
    base = replay(size, cfg, menu, arm)
    profiles, days, pairs = [], [], []
    cases = [(0, 0.0)] + [
        (r, v) for r in range(1, len(SPEC["规则"])) for v in SPEC["门槛"] if r != 5 or v == 1
    ]
    for rule, bound in cases:
        changes = {}
        plan = {}
        for k in YEARS[1:]:
            raw, scale = menu[k, arm]
            mask = HISTORY[k].blocked(raw, bound, rule) if rule else np.zeros_like(raw, dtype=bool)
            changes[k] = int((mask & (base[k].orders != 0)).sum())
            plan[k, arm] = raw, np.where(mask, 0.0, scale)
        current = replay(size, cfg, plan, arm) if rule else base
        if (rule, bound) == (SPEC["主规则"], SPEC["主门槛"]):
            warm = {(2022, 0): initial[2022, 0]}
            pairs.extend(r for r in matched(160, job[:4], warm | base, warm | current) if r[5] != 2022)
        for alt in (0, 1):
            keys = (*YEARS[1:4], (2026, alt))
            path, metrics = amounts(current, keys, SPEC["日损"])
            if not rule:
                np.testing.assert_allclose(metrics, KNOWN[(*job, alt)], rtol=0, atol=1e-6)
            diff = compare(keys, current, base)
            revised = sum((abs(current[k].orders - base[k].orders) > 1e-7).sum() for k in keys)
            profiles.append([*job, rule, bound, alt, *metrics, sum(changes[k] for k in keys), revised, *diff])
            days.append(path)
    return profiles, np.stack(days), pairs


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()),
        "锁定资料变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/relative_entry.py"))}
    output = OUTPUT / "proof.json"
    if output.exists():
        receipt = read(output)
        require(all(receipt[k] == v for k, v in meta.items()), "版本变化")
        require(all(digest(OUTPUT / f) == v for f, v in receipt["files"].items()), "归档变化")
        print("已核验", OUTPUT)
        return
    history()
    jobs = [
        (float(s), tick, *env, cut, arm)
        for s, cut, arm in SPEC["账户"]
        for tick in SPEC["时点"]
        for env in SPEC["费用"]
    ]
    print("合约偏离回放", len(jobs), time.monotonic() - start, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cols = (
        ["规模", "入场", "高费", "退出", "止损距离", "策略", "规则", "门槛", "名单"]
        + fields()
        + ["影响原始开仓", "开仓变化", "增量", "每小时增量", "去五日", "去一币"]
    )
    files = {}
    for index, name, columns in [
        (0, "profiles.csv", cols),
        (2, "positions.csv", list(tab(PRIOR / "positions.csv").columns)),
    ]:
        rows = [r for item in data for r in item[index]]
        require(all(len(r) == len(columns) for r in rows), "列数变化")
        write_csv(OUTPUT / name, columns, rows)
        files[name] = digest(OUTPUT / name)
    np.savez_compressed(OUTPUT / "daily.npz", pnl=np.concatenate([r[1] for r in data]))
    files["daily.npz"] = digest(OUTPUT / "daily.npz")
    frozen(output, {**meta, "files": files, "elapsed": time.monotonic() - start})
    print("核验通过", len(data), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
