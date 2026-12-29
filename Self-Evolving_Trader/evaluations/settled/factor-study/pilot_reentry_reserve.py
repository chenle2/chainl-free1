from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_allocation_feedback import fit
from pilot_breadth_exit import DATA, QUEUE, YEARS, portion, shortlist
from pilot_carry_window import checks
from pilot_minimum_orders import matched
from pilot_stop_exposure import compare, replay
from pilot_stop_reentry import OUTPUT as PRIOR
from pilot_stop_reentry import SPEC as BASE
from pilot_stop_reentry import baselines, records, reference_data
from pilot_time_coverage import prepare_all
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.reentry_limits import adjust, closing_history
from sim.reentry_reserve import reserve, state_at
from sim.regime_observation import digest

OUTPUT = HOME / "reentry-budget-164"
PLAN = OUTPUT.with_suffix(".json")
KEY = "612704af8981acc6b1ff1c334cbce1100da2bcde01d5b6f2aeea7cd10397f57e"
SPEC = read(PLAN)["design"]
KNOWN = {}


def contexts(base, cfg, ref):
    state = {}
    for k in YEARS[1:]:
        args = list(portion(k, 0, 12))
        np.testing.assert_array_equal(args[0], DATA[k].clock)
        args[6] = base[k, 0][0]
        order = shortlist(*args[1:8], args[9], cfg)
        book = state_at(args[0], ref[k].trades, order, QUEUE[k][1], int(cfg[2]))
        cut = len(args[0]) // 2
        known = ref[k].trades[ref[k].trades[:, 0] < args[0][cut] + int(cfg[2]) * 60]
        prefix = state_at(args[0][: cut + 1], known, order[: cut + 1], QUEUE[k][1, : cut + 1], int(cfg[2]))
        np.testing.assert_array_equal(book.prior[: cut + 1], prefix.prior)
        np.testing.assert_array_equal(book.opened_at[: cut + 1], prefix.opened_at)
        prior = closing_history(args[0], args[1], ref[k].trades, 20, int(cfg[2]))
        state[k] = book, prior
    return state


def batch(job):
    group, delay, stress, wait = job
    size = BASE["组合"][group][0]
    cfg, initial, base, ref = reference_data(*job)
    state = contexts(base, cfg, ref)
    profiles, days = records(job, ref, ref, {}, 0, 0)
    profiles = [r + [0.0] * 6 for r in profiles]
    pairs = []
    for hours in SPEC["时长"]:
        shrink = {k: adjust(state[k][1], *base[k, 0], size, hours, 1)[0] for k in YEARS[1:]}
        lower = None
        for policy in range(1, len(SPEC["规则"])):
            signals = {}
            blocked = {}
            for k in YEARS[1:]:
                goal, original = base[k, 0]
                limit = reserve(state[k][0], original, shrink[k], policy)
                blocked[k] = limit != original
                signals[k, 0] = goal, limit
            current = replay(size, cfg, signals, 0) if any(v.any() for v in blocked.values()) else ref
            result, path = records(job, ref, current, blocked, policy, hours)
            if policy == 1:
                lower = current
            for alt, r in enumerate(result):
                keys = (*YEARS[1:4], (2026, alt))
                if policy == 1:
                    np.testing.assert_allclose(
                        [r[i] for i in [11, 13, 14, 18, 20, 21]], KNOWN[(*job, hours, alt)], rtol=0, atol=1e-6
                    )
                difference = compare(keys, current, lower)
                added = sum(((current[k].orders != 0) & (ref[k].orders == 0)).sum() for k in keys)
                removed = sum(((current[k].orders == 0) & (ref[k].orders != 0)).sum() for k in keys)
                profiles.append([*r, *difference, added, removed])
            days.extend(path)
            if policy == SPEC["主规则"] and hours == SPEC["主时间"]:
                warm = {(2022, 0): initial[2022, 0]}
                pairs.extend(
                    [group, *r]
                    for r in matched(164, (size, delay, stress, wait), warm | ref, warm | current)
                    if r[5] != 2022
                )
    return profiles, np.stack(days), pairs


def main(n):
    started = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()),
        "研究输入变动",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/reentry_reserve.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        data = read(proof)
        require(all(data[k] == v for k, v in meta.items()), "程序变化")
        require(all(digest(OUTPUT / f) == h for f, h in data["files"].items()), "输出变化")
        print("已核验", OUTPUT)
        return
    baseline = tab(PRIOR / "profiles.csv")
    for r in baseline.itertuples():
        if r.规则 == 1 and r.时长 in SPEC["时长"]:
            KNOWN[r.组合, r.入场, r.高费, r.退出, r.时长, r.名单] = [
                r.净收益,
                r.回撤,
                r.日损,
                r.开仓,
                r.手续费,
                r.资金费,
            ]
    require(len(KNOWN) == 288, "时长对照不全")
    baselines()
    prepare_all()
    checks()
    fit()
    jobs = [(g, d, *e) for g in SPEC["原始组"] for d in BASE["入场分钟"] for e in BASE["费用"]]
    print("独立预算", len(jobs), time.monotonic() - started, flush=True)
    with ProcessPoolExecutor(max_workers=min(n, len(jobs)), mp_context=get_context("fork")) as pool:
        results = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    columns = list(baseline.columns) + [
        "相对缩量",
        "相对缩量时均",
        "相对缩量去五日",
        "相对缩量去一币",
        "新增",
        "取消",
    ]
    files = {}
    for index, name, labels in [
        (0, "profiles.csv", columns),
        (2, "positions.csv", list(tab(PRIOR / "positions.csv").columns)),
    ]:
        rows = [r for block in results for r in block[index]]
        require(all(len(r) == len(labels) for r in rows), "报表结构错误")
        write_csv(OUTPUT / name, labels, rows)
        files[name] = digest(OUTPUT / name)
    np.savez_compressed(OUTPUT / "daily.npz", pnl=np.concatenate([r[1] for r in results]))
    files["daily.npz"] = digest(OUTPUT / "daily.npz")
    frozen(proof, {**meta, "files": files, "elapsed": time.monotonic() - started})
    print("复验完成", time.monotonic() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
