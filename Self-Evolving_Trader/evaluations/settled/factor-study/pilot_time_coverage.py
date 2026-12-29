from __future__ import annotations

import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import (
    MEASURES,
    YEARS,
    configure,
    execute,
    portion,
    settings,
    simulate,
    summarize,
)
from pilot_delay_attribution import losses
from pilot_minimum_orders import matched
from pilot_monthly_feedback import FORECAST, prepare, publish
from pilot_venue_risk import ENVIRONMENT, context
from pilot_venue_risk import OUTPUT as PREVIOUS
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.time_coverage import factors

OUTPUT = HOME / "time-coverage-145"
PLAN = OUTPUT.with_suffix(".json")
KEY = "061cd2c7a36a0f5d549fb4baf0bee2e91977a26253013f2086f52c0562d183b6"
SPEC = read(PLAN)["design"]
CHECK = {}


def targets(key, size, mode, start):
    args = portion(key, 0, 12)
    return factors(
        args[6],
        FORECAST[key, SPEC["训练期"], "原"],
        *ENVIRONMENT[key],
        args[0],
        size,
        mode,
        start,
        SPEC["时长"],
        SPEC["覆盖"],
        SPEC["现货最少"],
    )


def simulate_changes(job, cfg, ref, features, scales):
    current = {(2022, 0): ref[2022, 0]}
    for key in YEARS[1:]:
        year = key[0]
        state = (SPEC["资金"], -1, SPEC["资金"], False) if year == 2023 else current[year - 1, 0].end
        scale = scales[key]
        held, chosen = features[key]
        changed = int(((scale != 1.0) & (chosen != 0) & (held.direction == 0)).sum())
        item = execute(key, job, state, portion(key, 0, 12), cfg, scale, changed)
        old = ref[key].orders
        item.stats = np.r_[
            item.stats,
            ((item.orders != 0) & (old == 0)).sum(),
            ((item.orders == 0) & (old != 0)).sum(),
            (abs(item.orders - old) > 1e-7).sum(),
        ]
        current[key] = item
    return current


def simulation(job):
    _, delay, stress, wait = job
    cfg = settings((2, 24, delay, stress, wait))
    cfg[3] = 7.5 if stress else MEASURES["commission"]
    cfg[4] = MEASURES["increment"] + (8.0 if stress else 0)
    features = {}
    ref = simulate(job, cfg, 0, 0, {}, features)
    return cfg, ref, features


def report(job, cfg, ref, current, mode, value, limit):
    rows, assets, daily, episodes, orders = [], [], [], [], []
    for alt in (0, 1):
        keys = ((2023, 0), (2024, 0), (2025, 0), (2026, alt))
        row, items, days = summarize(job, value, mode, 2023, alt, current, ref)
        changes = [float((current[k].pnl - ref[k].pnl).sum()) for k in keys]
        rows.append([*row, *changes])
        assets.extend(items)
        daily.append(days)
        breaches, fills = losses(current, cfg, alt, keys, job, mode, limit)
        episodes.extend([r[:4] + [value] + r[4:] for r in breaches])
        orders.extend([r[:4] + [value] + r[4:] for r in fills])
    return rows, assets, daily, episodes, orders


def batch(job):
    cfg, ref, original = simulation(job)
    rows, assets, daily, pairs, episodes, orders = [], [], [], [], [], []
    cases = [(0, 0), (1, 0)]
    cases.extend((m, t) for m in range(2, len(SPEC["规则"])) for t in SPEC["时刻"])
    cases.extend((2, t) for t in SPEC["平移时刻"])
    for mode, start in cases:
        if mode:
            scales = {k: targets(k, job[0], mode, start) for k in YEARS[1:]}
            current = simulate_changes(job, cfg, ref, original, scales)
        else:
            current = ref
        if mode == 2 and start == SPEC["主时刻"]:
            pairs.extend(r for r in matched(145, job, ref, current) if r[5] != 2022)
        records = report(job, cfg, ref, current, mode, start, SPEC["日损"])
        if mode in (0, 1, 6) and start == 0:
            for alt, row in enumerate(records[0]):
                expected = CHECK[(*job, 7 if mode == 6 else mode, alt)]
                np.testing.assert_allclose([row[9], row[11], row[12], row[13]], expected, atol=1e-6, rtol=0)
        for items, part in zip((rows, assets, daily, episodes, orders), records, strict=True):
            items.extend(part)
    return rows, assets, np.stack(daily), pairs, episodes, orders


def risk_files(destination, data, parameter):
    files = {}
    for i, name in [(4, "breaches.csv"), (5, "marks.csv")]:
        with (PREVIOUS / name).open(encoding="utf-8-sig") as f:
            fields = next(csv.reader(f))
        fields.insert(4, parameter)
        rows = [row for block in data for row in block[i]]
        require(all(len(r) == len(fields) for r in rows), "触线记录数量异常")
        write_csv(destination / name, fields, rows)
        files[name] = digest(destination / name)
    return files


def prepare_all():
    configure()
    prepare()
    context()


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()), "输入变化"
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/time_coverage.py"))}
    target = OUTPUT / "proof.json"
    if target.exists():
        proof = read(target)
        require(all(proof[k] == v for k, v in meta.items()), "归档版本变化")
        require(
            all(digest(OUTPUT / k) == h for k, h in (proof["files"] | proof["risk"]).items()), "归档文件变化"
        )
        print("已验证归档", OUTPUT)
        return
    prepare_all()
    for row in tab(PREVIOUS / "profiles.csv").itertuples():
        if row.规则 in (0, 1, 7):
            CHECK[row.规模, row.入场, row.高费, row.退出, row.规则, row.名单] = (
                row.净收益,
                row.回撤,
                row.日损,
                row.开仓,
            )
    jobs = [(float(s), *env) for s in SPEC["规模"] for env in SPEC["环境"]]
    print("时段对照", len(jobs), time.monotonic() - start, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    risk = risk_files(OUTPUT, data, "开始时")
    publish(OUTPUT, data, {**meta, "risk": risk, "elapsed": time.monotonic() - start}, "开始时")
    print("时间和覆盖复核", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
