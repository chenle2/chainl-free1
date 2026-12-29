from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_allocation_feedback import fit
from pilot_breadth_exit import QUEUE, YEARS, portion, shortlist
from pilot_budget_sensitivity import amounts, fields
from pilot_carry_window import checks
from pilot_minimum_orders import matched
from pilot_stop_exposure import OUTPUT as PRIOR
from pilot_stop_exposure import compare, make_schedules, replay
from pilot_time_coverage import prepare_all, simulation
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.holding_band import keep, proposes, tenure
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "holding-band-156"
PLAN = OUTPUT.with_suffix(".json")
KEY = "a3ae9e47cd97cea4712c817953d68013949b4c44aa6020deffa1bbb30e8f7ada"
SPEC = read(PLAN)["design"]
CONTROL = {}


def candidates(options, arm, cfg, threshold):
    ready = {}
    for k in YEARS[1:]:
        args = list(portion(k, 0, 12))
        rank, _ = options[k, arm]
        args[6] = rank
        wanted = shortlist(*args[1:8], args[9], cfg)
        raised = proposes(rank, wanted, args[2][:, 2], args[1], threshold, cfg[1] * 0.98)
        args[6] = raised
        possible = shortlist(*args[1:8], args[9], cfg)
        valid = np.where(possible != 0, raised, 0.0)
        ready[k] = wanted, valid, tenure(wanted, valid, args[1])
    return ready


def held(options, arm, cfg, eligibility, horizon):
    selected = {}
    changes = {}
    for key in YEARS[1:]:
        args = list(portion(key, 0, 12))
        original = eligibility[key][0]
        revised, scale, sticky = keep(*options[key, arm], *eligibility[key], horizon, QUEUE[key][1])
        args[6] = revised
        active = shortlist(*args[1:8], args[9], cfg)
        require(np.array_equal(active[original != 0], original[original != 0]), "原本合格的仓位被挤出")
        require((active[sticky] != 0).all() and not scale[sticky].any(), "持有目标限额错误")
        selected[key, arm] = revised, scale
        changes[key] = sticky
    return selected, changes


def batch(job):
    size, delay, high, wait, cut, arm = job
    cfg, initial, features = simulation((2.0, delay, high, wait))
    cfg[5] = cut
    menu = make_schedules(features)
    base = replay(size, cfg, menu, arm)
    rows, days, pairs = [], [], []
    for alt in (0, 1):
        keys = (*YEARS[1:4], (2026, alt))
        daily, stats = amounts(base, keys, SPEC["日损"])
        np.testing.assert_allclose(stats, CONTROL[(*job, alt)], atol=1e-6, rtol=0)
        rows.append([*job, 0, 0, alt, *stats, 0, 0, 0, 0, 0, 0])
        days.append(daily)
    for barrier in SPEC["门槛"]:
        allowed = candidates(menu, arm, cfg, barrier)
        for horizon in SPEC["等待"]:
            plan, affected = held(menu, arm, cfg, allowed, horizon)
            current = replay(size, cfg, plan, arm)
            for k in YEARS[1:]:
                require(not current[k].orders[affected[k]].any(), "本应只延续原仓的位置出现开仓")
            if barrier == SPEC["主门槛"] and horizon == SPEC["主等待"]:
                warm = {(2022, 0): initial[2022, 0]}
                pairs.extend(r for r in matched(156, job[:4], warm | base, warm | current) if r[5] != 2022)
            for alt in (0, 1):
                keys = (*YEARS[1:4], (2026, alt))
                daily, stats = amounts(current, keys, SPEC["日损"])
                effect = compare(keys, current, base)
                proposals = sum(affected[k].sum() for k in keys)
                revised = sum((abs(current[k].orders - base[k].orders) > 1e-8).sum() for k in keys)
                rows.append([*job, horizon, barrier, alt, *stats, proposals, revised, *effect])
                days.append(daily)
    return rows, np.stack(days), pairs


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "方案输入变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/holding_band.py"))}
    output = OUTPUT / "proof.json"
    if output.exists():
        proof = read(output)
        require(all(proof[k] == v for k, v in meta.items()), "程序版本变化")
        require(all(digest(OUTPUT / k) == h for k, h in proof["files"].items()), "结果发生变化")
        print("已核对", OUTPUT)
        return
    for r in tab(PRIOR / "profiles.csv").itertuples():
        if [r.规模, r.止损距离, r.策略] in SPEC["账户"]:
            CONTROL[r.规模, r.入场, r.高费, r.退出, r.止损距离, r.策略, r.名单] = [
                getattr(r, field) for field in fields()
            ]
    require(len(CONTROL) == 48, "对照数量不完整")
    prepare_all()
    checks()
    fit()
    jobs = [
        (float(s), minute, *env, cut, mode)
        for s, cut, mode in SPEC["账户"]
        for minute in SPEC["时点"]
        for env in SPEC["费用"]
    ]
    print("持仓延续", len(jobs), time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        results = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    columns = ["规模", "入场", "高费", "退出", "止损距离", "策略", "宽限", "门槛", "名单"] + fields()
    columns += ["候选小时合约", "开仓变化", "增量", "每小时增量", "去五日", "去一币"]
    files = {}
    for idx, name, header in [
        (0, "profiles.csv", columns),
        (2, "positions.csv", list(tab(PRIOR / "positions.csv").columns)),
    ]:
        body = [r for block in results for r in block[idx]]
        require(all(len(r) == len(header) for r in body), "记录长度异常")
        write_csv(OUTPUT / name, header, body)
        files[name] = digest(OUTPUT / name)
    np.savez_compressed(OUTPUT / "daily.npz", pnl=np.concatenate([r[1] for r in results]))
    files["daily.npz"] = digest(OUTPUT / "daily.npz")
    frozen(output, {**meta, "files": files, "elapsed": time.monotonic() - t})
    print("结束", len(results), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
