from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_boundary_liquidity import SPEC as DEPTH
from pilot_cash_router import BLOCKS
from pilot_conditional_fills import (
    COLS,
    CONFIGS,
    DATE,
    HEAD,
    INPUTS,
    ROLL,
    STARTS,
    conditions,
    profile,
    replay,
    score_month,
    score_short,
)
from pilot_conditional_fills import SPEC as RETRY
from pilot_opposing_pressure import CONTEXT
from pilot_reentry_budget import FULL, OLD, SHORT, TRADES, load_controls
from pressure_audit import HOME

from sim.boundary_liquidity import boundary_plan, predicted_depth
from sim.feedback import require
from sim.flow_reversal import reserve_hours, splice
from sim.group_ledger import frozen, read
from sim.mark_spread import admission, price_dislocation
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "mark-spread-233"
PLAN = OUTPUT.with_suffix(".json")
KEY = "35566f4b0f6627b47f769e664f70073fec7df2017aad3e415f7ad571fb400dac"
SPEC = read(PLAN)["design"]
PROPOSAL = {}
REPORT = []


def prepare():
    load_controls()
    for key, s in BLOCKS.items():
        path = CONTEXT / f"{key[0]}-{key[1]}.npz"
        require(digest(path) == read(CONTEXT / "proof.json")["files"][path.name], "持仓资料摘要异常")
        with np.load(path, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["clock"], s["clock"])
            np.testing.assert_array_equal(f["symbols"], s["symbols"][s["ranges"][:, 0]])
            oi = f["factors"][:, :, 1]
        picks = []
        values = np.full((len(s["clock"]), len(s["symbols"][0]), 4), np.nan)
        for a, b in s["ranges"]:
            args = (
                s["clock"][a:b],
                s["tape"][a:b],
                s["mark"][a:b],
                s["blocked"][a:b],
                oi[a:b],
                s["symbols"][a:b],
            )
            result = price_dislocation(*args, SPEC)
            cut = (b - a) // 2
            if cut > SPEC["风险小时"]:
                test = [v[:cut].copy() for v in args]
                for j in (1, 2):
                    test[j][-1, SPEC["初判"] :] = np.nan
                earlier = price_dislocation(*test, SPEC)
                np.testing.assert_array_equal(earlier[0], result[0][:, :, :cut])
                for i in range(1, 6):
                    np.testing.assert_array_equal(earlier[i], result[i][: len(earlier[i])])
            picks.append(result[0])
            values[result[1] + a] = np.stack(result[2:], axis=2)
        signal = np.concatenate(picks, axis=2)
        for ban in (0, 1):
            for mode, hold in enumerate(SPEC["期限"]):
                if mode in (0, 12):
                    continue
                order, enter = reserve_hours(s["clock"], s["ranges"], signal[ban, mode], SPEC["偏移"], hold)
                depth = predicted_depth(
                    s["clock"], s["ranges"], s["tape"], s["symbols"], s["lots"], order, DEPTH
                )
                targets, allow, _ = boundary_plan(
                    order, np.tile(enter[:, None], (1, oi.shape[1])), depth, 96.0, 5
                )
                PROPOSAL[key, ban, mode] = (targets, allow)
                for h in np.flatnonzero(enter):
                    j = abs(order[h, 0]) - 1
                    REPORT.append(
                        [
                            *key,
                            ban,
                            mode,
                            int(s["clock"][h]),
                            s["symbols"][h, j],
                            int(np.sign(order[h, 0])),
                            *values[h, j],
                            int(allow[h, j]),
                        ]
                    )


def strategy(job):
    e, b, m = job
    cfg, active = conditions((e, SPEC["维持率"], b, SPEC["候选"], SPEC["隔夜"], SPEC["复投"], 0))
    require(cfg[0] == SPEC["本金"] and cfg[1] == SPEC["杠杆"] and cfg[2] == SPEC["名义"], "参与预算变化")
    enabled = {}
    policies = {}
    standalone = m == 11
    for a in (0, 1):
        initial = profile(cfg, 2, RETRY["规则"][0], len(DATE[a]))
        if not m:
            policies[a], enabled[a] = initial, active[a]
        else:
            policies[a], enabled[a] = admission(active[a], standalone, initial)
    if m not in (0, 12):
        lag = int(cfg[8])
        for key, s in BLOCKS.items():
            a = key[1]
            src = INPUTS[lag, 200, key]
            d = (s["clock"] - DATE[a][0]) // 86400
            valid = (d >= 0) & (d < len(DATE[a]))
            paused = np.zeros(len(d), bool)
            paused[valid] = ~active[a][d[valid]]
            extra, access = PROPOSAL[key, b, m]
            target, permit = splice(src[6], src[7], extra, access, paused, standalone)
            if not standalone:
                require(not np.any(src[6][paused]), "原版在暂停日有持仓")
                np.testing.assert_array_equal(permit[~paused], src[7][~paused])
            target.setflags(write=False)
            permit.setflags(write=False)
            INPUTS[lag, 200, key] = (*src[:6], target, permit)
    return cfg, enabled, policies


def run(job):
    e, ban, mode = job
    cfg, active, policies = strategy(job)
    records = []
    samples = []
    trades = {}
    for alt, label, a, b, parts, months in STARTS:
        full = label == "全程"
        code, stamp, ledger, state, trace, _ = replay(cfg, active, policies, alt, a, b, parts, full)
        metrics, success = score_month(CONFIGS[alt][a], code, stamp, ledger, state, months)
        if mode in (0, 12):
            old = OLD[e, ban, alt, label]
            require(
                code == old.状态
                and metrics[2] == old.结清天数
                and metrics[33] == old.最长双达标
                and abs(old.已结净额 - metrics[5]) < 1e-6,
                "原账户未复现",
            )
            if full:
                np.testing.assert_array_equal(ledger, FULL[e, ban, alt])
                np.testing.assert_array_equal(trace, TRADES[e, ban, alt])
        records.append([*job, alt, label, *metrics])
        if full:
            samples.append(([*job, alt], ledger))
            trades["-".join(map(str, (*job, alt)))] = trace
        if success:
            folder = OUTPUT / "qualified"
            folder.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(folder / ("-".join(map(str, (*job, alt, label))) + ".npz"), ledger=ledger)
    grid = np.empty((len(ROLL), len(COLS) + 4))
    for i, (_, alt, a, b, parts) in enumerate(ROLL):
        code, stamp, ledger, state, _, _ = replay(cfg, active, policies, alt, a, b, parts, False)
        grid[i] = score_short(code, stamp, ledger, state)
    if mode in (0, 12):
        np.testing.assert_array_equal(grid, SHORT[e, ban])
    return records, samples, trades, grid


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "实验资料变动",
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/mark_spread.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "结果变化",
        )
        return
    prepare()
    trained = time.monotonic()
    jobs = [(e, b, i) for e in SPEC["环境"] for b in (0, 1) for i in range(len(SPEC["信号"]))]
    run(jobs[0])
    ready = time.monotonic()
    print("已核对逐笔基准", len(jobs), ready - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results = list(pool.map(run, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    records = [v for result in results for v in result[0]]
    samples = [v for result in results for v in result[1]]
    trades = {k: v for result in results for k, v in result[2].items()}
    grid = np.stack([result[3] for result in results])
    head = (
        ["环境", "剔除", "模式", "名单", "起始月"]
        + HEAD
        + ["后续笔数", "后续金额", "新增首单", "预算收紧", "重试"]
    )
    require(
        len(records) == len(jobs) * len(STARTS) and all(len(v) == len(head) for v in records),
        "账户汇总字段不符",
    )
    write_csv(OUTPUT / "accounts.csv", head, records)
    write_csv(
        OUTPUT / "signals.csv",
        [
            "年份",
            "名单",
            "剔除",
            "模式",
            "时间",
            "标的",
            "方向",
            "前期偏离",
            "近期偏离",
            "主动净占",
            "持仓量变化",
            "准入",
        ],
        REPORT,
    )
    np.savez_compressed(
        OUTPUT / "windows.npz", grid=grid, jobs=np.array(jobs), starts=np.array([r[:2] for r in ROLL])
    )
    np.savez_compressed(
        OUTPUT / "samples.npz",
        ledger=np.stack([r[1] for r in samples]),
        jobs=np.array([r[0] for r in samples]),
    )
    np.savez_compressed(OUTPUT / "trades.npz", **trades)
    files = {
        name: digest(OUTPUT / name)
        for name in (
            "signals.csv",
            "accounts.csv",
            "windows.npz",
            "samples.npz",
            "trades.npz",
        )
    }
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "qualified").glob("*.npz")})
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "passed": int(grid[:, :, -2].sum()),
            "prepare": trained - t,
            "baseline": ready - trained,
            "elapsed": time.monotonic() - t,
        },
    )
    print("完成", len(records), grid.shape, int(grid[:, :, -2].sum()), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
