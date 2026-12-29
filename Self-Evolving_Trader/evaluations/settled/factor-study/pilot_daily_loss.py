from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import YEARS
from pilot_cash_rolling import COLS, summary
from pilot_exit_reserve import BLOCKS, CACHE, CAL, CONFIGS, HEAD, ROLL, config, prepare
from pilot_exit_reserve import OUTPUT as PRIOR
from pilot_leveraged_calendar import INPUTS, one, summarize
from pressure_audit import HOME, tab

from sim.calendar_windows import pieces
from sim.daily_loss_review import loss_scene
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.leveraged_day import simulate
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "loss-budget-187"
PLAN = OUTPUT.with_suffix(".json")
KEY = "d0c654040e34da3a50c39dcf5ba9131e6f7faf6068cde7f6cd38bc550c65e338"
SPEC = read(PLAN)["design"]
DAYS = {}
PREVIOUS = {}
PRICES = {}


def load_inputs():
    prepare(read(PLAN)["inputs"][str(CACHE / "proof.json")])
    with np.load(PRIOR / "windows.npz", allow_pickle=False) as file:
        np.testing.assert_array_equal(file["starts"], np.array([v[:2] for v in ROLL]))
        totals = file["grid"]
        for i, params in enumerate(file["jobs"]):
            PREVIOUS[tuple(params)] = totals[i]
    for row in tab(PRIOR / "months.csv").itertuples():
        PRICES[row.环境, row.维护率, row.配置, row.清仓阈值, row.剔除, row.名单, row.月份] = row
    for alt, label, a, b, _ in CAL:
        keys = (*YEARS[1:4], (2026, alt))
        lengths = [len(BLOCKS[k]["clock"]) for k in keys]
        for i in range(a, b, 24):
            DAYS[alt, i] = [(keys[j], first, last) for j, first, last in pieces(lengths, i, i + 24)]


def day(alt, start, cash, cfg, arm):
    ledger = np.zeros((1, 17))
    ledger[0, 11] = np.inf
    state = np.array([cash, cash, 0.0, cash, 0.0])
    origin = (CONFIGS[alt][start] + 28800) // 86400
    for key, a, b in DAYS[alt, start]:
        data = INPUTS[int(cfg[8]), arm, key]
        code, _, _ = simulate(*data, cfg, a, b, state, origin, ledger)
        if code:
            return code, None, None
    require(abs(state[0] - ledger[0, 1]) < 1e-6 and ledger[0, 1] > 0, "当日金额未结清")
    return 0, ledger[0], state[3] - cash


def marginal(job, settings, baseline, alt, label, a, b, arm, scope, modified):
    rows = []
    flag, _, standard, _ = one((a, b), alt, arm, baseline, scope)
    if flag:
        return rows
    for i, base in enumerate(standard):
        index = a + i * 24
        initial = base[0]
        error, old, peak = day(alt, index, initial, baseline, arm)
        require(error == 0, "逐日基准中断")
        np.testing.assert_allclose(old, base, rtol=0, atol=1e-7)
        issue, new, high = day(alt, index, initial, settings, arm)
        changed = None if modified[i, 1] <= 0 else modified[i, 13]
        anchors = [
            *job,
            alt,
            label,
            int(CONFIGS[alt][index]),
            initial,
            base[13],
            peak,
            base[9],
            base[5],
            base[8],
            base[12],
            issue,
        ]
        if issue:
            rows.append([*anchors, None, None, None, None, None, None, None, changed, None, "无法复核"])
            continue
        direct = new[13] - base[13]
        propagated = None if changed is None else changed - new[13]
        rows.append(
            [
                *anchors,
                new[13],
                high,
                new[9],
                new[5],
                new[8],
                new[12],
                direct,
                changed,
                propagated,
                loss_scene(old, new, peak),
            ]
        )
    return rows


def run(job):
    e, m, pair, limit, ban, loss = job
    base = config(e, m, pair, limit)[0]
    settings = base.copy()
    settings[7] = loss
    arm = 10 if ban else 0
    fixed = loss == SPEC["控制"]
    rows = []
    details = []
    for alt, label, a, b, scope in CAL:
        flag, fail, ledger, state = one((a, b), alt, arm, settings, scope)
        result = summarize(CONFIGS[alt][a], ledger, state, flag, fail)
        if fixed:
            rec = PRICES[(*job[:-1], alt, label)]
            require(
                rec.状态 == flag
                and rec.达标天数 == result[8]
                and (flag or abs(rec.结算收益 - result[5]) < 1e-6),
                "控制月错误",
            )
        rows.append([*job, alt, label, *result])
        if m == 0.05 and pair == SPEC["原始参考"] and not fixed:
            details.extend(marginal(job, settings, base, alt, label, a, b, arm, scope, ledger))
    grid = np.empty((len(ROLL), len(COLS)))
    for i, (_, alt, a, b, scope) in enumerate(ROLL):
        flag, fail, ledger, state = one((a, b), alt, arm, settings, scope)
        grid[i] = summary(ledger, flag, fail, state[4])
    if fixed:
        np.testing.assert_array_equal(grid, PREVIOUS[job[:-1]])
    return rows, details, grid


def main(workers):
    clock = time.monotonic()
    expected = read(PLAN)["inputs"]
    require(digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in expected.items()), "研究输入变化")
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/daily_loss_review.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(meta[k] == old[k] for k in meta)
            and all(digest(OUTPUT / f) == h for f, h in old["files"].items()),
            "结果变化",
        )
        return
    load_inputs()
    jobs = [
        (e, m, i, t, ban, loss)
        for e in SPEC["环境"]
        for m in SPEC["维护率"]
        for i in SPEC["配置"]
        for t in SPEC["退出"]
        for ban in (0, 1)
        if not ban or (i == SPEC["原始参考"] and m == 0.05)
        for loss in SPEC["日损"]
    ]
    run(jobs[3])
    launch = time.monotonic()
    print("已对照", len(jobs), launch - clock, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        output = list(pool.map(run, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    prefix = ["环境", "维护率", "配置", "退出线", "排除", "日损线", "名单", "月份"]
    extras = [
        "日期",
        "期初",
        "原净额",
        "原峰值",
        "原最低损失",
        "原开仓",
        "原保护",
        "原触发",
        "复核状态",
        "同额净额",
        "同额峰值",
        "同额损失",
        "同额开仓",
        "同额保护",
        "同额触发",
        "直接变化",
        "连续净额",
        "资金变化",
        "情况",
    ]
    for index, (file, fields) in enumerate([("months.csv", HEAD), ("daily.csv", extras)]):
        rows = [v for result in output for v in result[index]]
        require(all(len(v) == len(fields) + len(prefix) for v in rows), "分类字段变化")
        write_csv(OUTPUT / file, prefix + fields, rows)
    grid = np.stack([v[2] for v in output])
    np.savez_compressed(
        OUTPUT / "windows.npz", jobs=np.asarray(jobs), starts=np.asarray([r[:2] for r in ROLL]), grid=grid
    )
    files = {f: digest(OUTPUT / f) for f in ("months.csv", "daily.csv", "windows.npz")}
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "jobs": len(jobs),
            "sets": len(ROLL),
            "passed": int(grid[:, :, -1].sum()),
            "prep": launch - clock,
            "run": time.monotonic() - launch,
        },
    )
    print(grid.shape, "达标", int(grid[:, :, -1].sum()), time.monotonic() - clock)


if __name__ == "__main__":
    main(int(sys.argv[1]))
