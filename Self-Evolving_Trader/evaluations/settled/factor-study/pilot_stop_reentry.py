from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_allocation_feedback import PICKS, fit, menus
from pilot_breadth_exit import DATA, YEARS
from pilot_budget_sensitivity import amounts, fields
from pilot_carry_window import checks
from pilot_minimum_orders import matched
from pilot_stop_exposure import OUTPUT as STRESS
from pilot_stop_exposure import compare, replay
from pilot_switch_stability import OUTPUT as SWITCH
from pilot_time_coverage import prepare_all, simulation
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.reentry_limits import adjust, closing_history
from sim.regime_observation import digest

OUTPUT = HOME / "stop-reentry-163"
PLAN = OUTPUT.with_suffix(".json")
KEY = "6efa581f59fee8f6ddb9361a8b5b3016e85db0ea806f8196eea715e84b0202a0"
SPEC = read(PLAN)["design"]
KNOWN = {}


def schedules(features, size, rule):
    result = {}
    for k in YEARS[1:]:
        options = menus(k, size, features[k])
        choices = PICKS[size, k[1], rule, 90]
        pieces = []
        for i, (left, right) in enumerate(DATA[k].spans):
            which = choices[(k[0] - 2023) * 12 + i]
            pieces.append(tuple(part[left:right] for part in options[which]))
        result[k, 0] = tuple(np.concatenate(slices) for slices in zip(*pieces, strict=True))
    return result


def reference_data(group, delay, stress, wait):
    size, cut, origin, policy = SPEC["组合"][group]
    cfg, initial, features = simulation((2.0, delay, stress, wait))
    cfg[5] = cut
    schedule = schedules(features, origin, policy)
    ref = replay(size, cfg, schedule, 0)
    return cfg, initial, schedule, ref


def records(job, reference, current, mask, mode, window):
    group, delay, stress, wait = job
    profiles, days = [], []
    for alt in (0, 1):
        keys = (*YEARS[1:4], (2026, alt))
        profit, stats = amounts(current, keys, SPEC["日损"])
        if mode == 0:
            expected = KNOWN[group, delay, stress, wait, alt]
            np.testing.assert_allclose([stats[i] for i in (0, 2, 3, 7, 9, 10)], expected, atol=1e-6, rtol=0)
        affected = (
            sum(int(np.count_nonzero(mask[k] & (reference[k].orders != 0))) for k in keys) if mode else 0
        )
        actual = sum(int((abs(reference[k].orders - current[k].orders) > 1e-7).sum()) for k in keys)
        difference = compare(keys, current, reference)
        require(abs(difference[0] - difference[1] * len(profit) * 24) < 1e-6, "时均与总额不符")
        if not actual:
            require(abs(difference[0]) < 1e-6, "无行为变化的规则计入贡献")
        profiles.append(
            [*job, *SPEC["组合"][group], mode, window, alt, *stats, affected, actual, *difference]
        )
        days.append(profit)
    return profiles, days


def batch(job):
    group, delay, stress, wait = job
    size = SPEC["组合"][group][0]
    cfg, initial, base, ref = reference_data(*job)
    info = {k: closing_history(DATA[k].clock, DATA[k].spans, ref[k].trades, 20, delay) for k in YEARS[1:]}
    logs = []
    profiles, days = records(job, ref, ref, {}, 0, 0)
    pairs = []
    for mode in range(1, len(SPEC["规则"])):
        for horizon in SPEC["时间"]:
            changed = {}
            active = {}
            for k in YEARS[1:]:
                rank, old = base[k, 0]
                scale, active[k] = adjust(info[k], rank, old, size, horizon, mode)
                changed[k, 0] = rank, scale
            current = replay(size, cfg, changed, 0) if any(v.any() for v in active.values()) else ref
            updated, period = records(job, ref, current, active, mode, horizon)
            profiles.extend(updated)
            days.extend(period)
            if mode != SPEC["主规则"] or horizon != SPEC["主时间"]:
                continue
            warm = {(2022, 0): initial[2022, 0]}
            pairs.extend(
                [group, *r]
                for r in matched(163, (size, delay, stress, wait), warm | ref, warm | current)
                if r[5] != 2022
            )
            for k in YEARS[1:]:
                src = DATA[k]
                affected = active[k] & ((ref[k].orders != 0) | (current[k].orders != 0))
                for h, j in zip(*np.nonzero(affected), strict=True):
                    moment = int(src.clock[h]) + delay * 60
                    age = int(info[k].age[h, j])
                    require(age >= 60, "尚未完整平仓")
                    logs.append(
                        [
                            *job,
                            *k,
                            moment,
                            src.symbols[h, j],
                            moment - age,
                            age,
                            ref[k].orders[h, j],
                            current[k].orders[h, j],
                        ]
                    )
    return profiles, np.stack(days), pairs, logs


def baselines():
    for r in tab(SWITCH / "profiles.csv").itertuples():
        if r.规则 != 3 or r.规模 not in (1, 1.5, 2):
            continue
        group = {1: 0, 1.5: 1, 2: 2}[r.规模]
        KNOWN[group, r.入场, r.高费, r.退出, r.名单] = r.净收益, r.回撤, r.日损, r.开仓, r.手续费, r.资金费
    for r in tab(STRESS / "profiles.csv").itertuples():
        group = {(2, 0.06, 1): 3, (2, 0.06, 2): 4, (3, 0.05, 2): 5}.get((r.规模, r.止损距离, r.策略))
        if group is not None:
            KNOWN[group, r.入场, r.高费, r.退出, r.名单] = (
                r.净收益,
                r.回撤,
                r.日损,
                r.开仓,
                r.手续费,
                r.资金费,
            )
    require(len(KNOWN) == 96, "原策略覆盖不全")


def main(n):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "研究计划变化",
    )
    source = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/reentry_limits.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        saved = read(proof)
        require(all(saved[k] == v for k, v in source.items()), "版本变化")
        require(all(digest(OUTPUT / f) == v for f, v in saved["files"].items()), "结果变化")
        print("已核对", OUTPUT)
        return
    baselines()
    prepare_all()
    checks()
    fit()
    jobs = [(g, d, *e) for g in range(len(SPEC["组合"])) for d in SPEC["入场分钟"] for e in SPEC["费用"]]
    print("准备完成", len(jobs), time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=min(n, len(jobs)), mp_context=get_context("fork")) as pool:
        outputs = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    prefix = ["组合", "入场", "高费", "退出"]
    header = (
        prefix
        + ["规模", "止损距离", "参考规模", "月度政策", "规则", "时长", "名单"]
        + fields()
        + ["触及开仓", "实际变化", "增量", "每小时增量", "去五日", "去一币"]
    )
    moves = prefix + ["年", "名单", "决策时点", "币种", "最近退出", "间隔秒", "原开仓", "新开仓"]
    pairs = ["组合", *list(tab(STRESS / "positions.csv").columns)]
    files = {}
    for index, path, labels in [
        (0, "profiles.csv", header),
        (2, "positions.csv", pairs),
        (3, "actions.csv", moves),
    ]:
        rows = [r for x in outputs for r in x[index]]
        require(all(len(r) == len(labels) for r in rows), "列数异常")
        write_csv(OUTPUT / path, labels, rows)
        files[path] = digest(OUTPUT / path)
    np.savez_compressed(OUTPUT / "daily.npz", pnl=np.concatenate([v[1] for v in outputs]))
    files["daily.npz"] = digest(OUTPUT / "daily.npz")
    frozen(proof, {**source, "files": files, "elapsed": time.monotonic() - t})
    print("止损后再开复核", len(jobs), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
