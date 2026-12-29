from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import DATA, YEARS
from pilot_leveraged_calendar import CALENDAR, CONFIGS, SPANS, parameters, summarize
from pilot_range_priority import OUTPUT as PRIOR
from pilot_range_priority import TARGETS, inputs, period
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.slot_cost import attribution, separate, vary_costs, without

OUTPUT = HOME / "slot-cost-174"
PLAN = OUTPUT.with_suffix(".json")
KEY = "3bf882c8e39cce1e3371155ec8ea33ec09b25bb69b6e0be345035f93234f0a65"
SPEC = read(PLAN)["design"]
CONTROL = {}
OFFSET = 10
METRICS = ["净收益", "毛收益", "手续费", "资金费", "开仓", "达标", "最差日", "最长连续"]


def prepare():
    inputs()
    for row in tab(PRIOR / "months.csv").itertuples():
        if row.策略 not in (0, 2) or row.排除标的 or row.止损比例 != SPEC["止损"]:
            continue
        CONTROL[row.环境, row.逐仓倍数, row.维护率, 0 if row.策略 == 0 else 3, row.名单, row.月份] = row
    for key in YEARS[1:]:
        for delay in (15, 18):
            base = TARGETS[key, delay, 0, 0]
            wide = TARGETS[key, delay, 2, 0]
            for arm, choices in enumerate(separate(base, wide)):
                TARGETS[key, delay, arm + OFFSET, 0] = choices


def configuration(env, lev, mm):
    params = (lev, SPEC["资金规则"], mm, SPEC["止损"])
    return vary_costs(parameters(0, *params), parameters(1, *params), env)


def contribution(key, metrics):
    if len(metrics) != 4:
        return []
    result = attribution(np.stack(metrics))
    for value in result:
        require(abs(value[0] - value[1] + value[2] + value[3]) < 1e-6, "分项净额不符")
    return [
        [*key, label, *v] for label, v in zip(("原目标为空", "原有一项", "整体", "交互"), result, strict=True)
    ]


def removal(cfg, arm, variant, first, last, parts, initial, key):
    instruments = set()
    delay = int(cfg[8])
    route = arm + OFFSET
    for k, a, b in parts:
        target = TARGETS[k, delay, route, 0][a:b]
        t, slot = np.nonzero(target)
        items = DATA[k].symbols[a:b][t, np.abs(target[t, slot]) - 1]
        instruments.update(items.tolist())
    deleted = []
    for asset in sorted(instruments):
        for k, a, b in parts:
            primary = TARGETS[k, delay, route, 0]
            filtered = primary.copy()
            filtered[a:b] = without(primary[a:b], DATA[k].symbols[a:b], asset)
            TARGETS[k, delay, route, 1] = filtered
        status, t, days, state = period(cfg, route, 1, variant, first, last, parts)
        r = summarize(CONFIGS[variant][first], days, state, status, t)
        delta = initial[5] - r[5] if not status and not initial[3] else None
        deleted.append(
            [
                *key,
                arm,
                asset,
                initial[3],
                initial[5],
                status,
                r[5],
                delta,
                initial[8],
                r[8],
                initial[9],
                r[9],
            ]
        )
    return deleted


def process(job):
    env, lev, mm, variant, label, first, last = job
    cfg = configuration(env, lev, mm)
    parts = SPANS[variant, label]
    rows = []
    deletion = []
    metrics = []
    key = job[:5]
    for arm in range(len(SPEC["政策"])):
        status, t, days, state = period(cfg, arm + OFFSET, 0, variant, first, last, parts)
        values = summarize(CONFIGS[variant][first], days, state, status, t)
        if env in (0, 1) and arm in (0, 3):
            ref = CONTROL[env, lev, mm, arm, variant, label]
            require(
                status == ref.状态 and values[9] == ref.最长连续 and values[8] == ref.达标天数,
                "原始结果无法重现",
            )
            if not status:
                require(abs(values[5] - ref.结算收益) < 1e-6, "结算额无法重现")
        rows.append([*key, arm, *values])
        if arm < 4 and not status:
            metrics.append(
                [
                    values[5],
                    days[:, 2].sum(),
                    days[:, 3].sum(),
                    days[:, 4].sum(),
                    days[:, 5].sum(),
                    values[8],
                    values[12],
                    values[9],
                ]
            )
        if env in (0, 1) and lev == 3 and mm == 0.05 and arm in SPEC["留一政策"]:
            deletion.extend(removal(cfg, arm, variant, first, last, parts, values, key))
    return rows, contribution(key, metrics), deletion


def main(workers):
    begin = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "冻结输入有误",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/slot_cost.py"))}
    proof = OUTPUT / "proof.json"
    if proof.is_file():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / f) == h for f, h in old["files"].items()),
            "结果变化",
        )
        print("结果核对完成")
        return
    prepare()
    jobs = [
        (env, lev, mm, variant, *s)
        for env in range(len(SPEC["环境"]))
        for lev in SPEC["杠杆"]
        for mm in SPEC["维护率"]
        for variant in (0, 1)
        for s in CALENDAR[variant]
        if not variant or s[0] >= "2026-01"
    ]
    process(jobs[0])
    prep = time.monotonic() - begin
    print("已准备", len(jobs), prep, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        sets = list(pool.map(process, jobs, chunksize=4))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    labels = ["环境", "逐仓倍数", "维护率", "名单", "月份"]
    cols = [
        ["months.csv", [*labels, "策略", *list(tab(PRIOR / "months.csv").columns[8:])]],
        ["drivers.csv", [*labels, "来源", *METRICS]],
        [
            "removal.csv",
            [
                *labels,
                "策略",
                "剔除",
                "原状态",
                "原始",
                "新状态",
                "剔除后",
                "差额",
                "原达标",
                "新达标",
                "原最长",
                "新最长",
            ],
        ],
    ]
    files = {}
    for i, (file, head) in enumerate(cols):
        rows = [r for s in sets for r in s[i]]
        require(rows and all(len(r) == len(head) for r in rows), "字段不符")
        write_csv(OUTPUT / file, head, rows)
        files[file] = digest(OUTPUT / file)
        print(file, len(rows), flush=True)
    frozen(proof, {**meta, "files": files, "prepare": prep, "elapsed": time.monotonic() - begin})


if __name__ == "__main__":
    main(int(sys.argv[1]))
