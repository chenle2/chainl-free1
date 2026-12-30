from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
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
    startup,
)
from pilot_conditional_fills import SPEC as RETRY
from pilot_pressure_sizing import OUTPUT as PRIOR
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.opposing_pressure import decision_values, remove_conflicts
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "opposing-pressure-222"
PLAN = OUTPUT.with_suffix(".json")
KEY = "6a3d62184427273b1475f01f09a2c405a9add4d9deb4db7aae68a5fcc923ae96"
SPEC = read(PLAN)["design"]
CONTEXT = HOME / "positions-54"
FEATURES = {}
OLD = {}
SHORT = {}
FULL = {}
TRADES = {}


def prepare():
    startup()
    cert = read(CONTEXT / "proof.json")
    for key, s in BLOCKS.items():
        file = CONTEXT / f"{key[0]}-{key[1]}.npz"
        require(digest(file) == cert["files"][file.name], "五分钟资料变动")
        with np.load(file, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["clock"], s["clock"])
            np.testing.assert_array_equal(f["symbols"], s["symbols"][s["ranges"][:, 0]])
            oi = f["factors"][:, :, 1]
        raw = s["tape"]
        ranges = s["ranges"]
        planned = decision_values(raw, oi, ranges, SPEC["观测"])
        for a, b in ranges:
            mid = (b - a) // 2
            if mid < 2:
                continue
            prefix = raw[a : a + mid].copy()
            prefix[-1, SPEC["观测"] :] = np.nan
            earlier = decision_values(prefix, oi[a : a + mid], np.array([[0, mid]]), SPEC["观测"])
            np.testing.assert_array_equal(earlier, planned[a : a + mid])
        FEATURES[key] = planned
    for r in tab(PRIOR / "accounts.csv").itertuples():
        if (
            not r.调节
            and not r.补单
            and r.候选 == SPEC["候选"]
            and r.隔夜规则 == SPEC["隔夜"]
            and r.复投 == SPEC["复投"]
        ):
            OLD[r.环境, r.剔除, r.名单, r.起始月] = r
    with np.load(PRIOR / "windows.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["starts"], np.array([r[:2] for r in ROLL]))
        grid = f["grid"]
        for i, row in enumerate(f["jobs"]):
            if not row[-1]:
                SHORT[int(row[0]), int(row[2])] = grid[i]
    with (
        np.load(PRIOR / "samples.npz", allow_pickle=False) as f,
        np.load(PRIOR / "trades.npz", allow_pickle=False) as fills,
    ):
        days = f["ledger"]
        for i, (e, mm, b, n, k, u, r, z, alt) in enumerate(f["jobs"]):
            if (mm, n, k, u, r, z) == (SPEC["维护率"], SPEC["候选"], SPEC["隔夜"], SPEC["复投"], 0, 0):
                name = f"{int(e)}-{mm}-{int(b)}-{int(n)}-{int(k)}-{u}-0-0-{int(alt)}"
                FULL[int(e), int(b), int(alt)] = days[i]
                TRADES[int(e), int(b), int(alt)] = fills[name]


def strategy(job):
    e, ban, mode = job
    cfg, active = conditions((e, SPEC["维护率"], ban, SPEC["候选"], SPEC["隔夜"], SPEC["复投"], 0))
    require(
        cfg[0] == SPEC["本金"]
        and cfg[1] == SPEC["杠杆"]
        and cfg[2] == SPEC["初始倍数"]
        and int(cfg[8]) > SPEC["观测"],
        "执行预算或时点偏离",
    )
    policies = {a: profile(cfg, SPEC["隔夜"], RETRY["规则"][0], len(DATE[a])) for a in (0, 1)}
    events = []
    for key, features in FEATURES.items():
        slot = (int(cfg[8]), 200, key)
        source = INPUTS[slot]
        signals, allowed = source[6:]
        args = (SPEC["价格"], SPEC["主动"], mode)
        ranges = source[1]
        targets, permits, codes = remove_conflicts(signals, allowed, features, ranges, *args)
        for a, b in ranges:
            stop = a + (b - a) // 2
            if stop == a:
                continue
            prefix = remove_conflicts(
                signals[a:stop], allowed[a:stop], features[a:stop], np.array([[0, stop - a]]), *args
            )
            for x, y in zip(prefix, (targets, permits, codes), strict=True):
                np.testing.assert_array_equal(x, y[a:stop])
        positions, slots = np.nonzero(codes)
        for t, k in zip(positions, slots, strict=True):
            v = int(signals[t, k])
            j = abs(v) - 1
            events.append(
                (
                    *job,
                    *key,
                    int(source[0][t]),
                    int(k),
                    BLOCKS[key]["symbols"][t, j],
                    int(np.sign(v)),
                    int(codes[t, k]),
                    *features[t, j],
                    int(allowed[t, j]),
                    int(permits[t, j]),
                    *signals[t],
                    *targets[t],
                )
            )
        targets.setflags(write=False)
        permits.setflags(write=False)
        INPUTS[slot] = (*source[:6], targets, permits)
    return cfg, active, policies, events


def run(job):
    e, ban, mode = job
    cfg, active, policies, events = strategy(job)
    records = []
    samples = []
    trades = {}
    for alt, label, a, b, parts, months in STARTS:
        full = label == "全程"
        code, stamp, ledger, state, trace, _ = replay(cfg, active, policies, alt, a, b, parts, full)
        metrics, success = score_month(CONFIGS[alt][a], code, stamp, ledger, state, months)
        if not mode:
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
    if not mode:
        np.testing.assert_array_equal(grid, SHORT[e, ban])
    return records, samples, trades, grid, events


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "实验资料变化",
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/opposing_pressure.py"))}
    if proof.exists():
        saved = read(proof)
        require(
            all(saved[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / f) == v for f, v in saved["files"].items()),
            "凭据不符",
        )
        return
    prepare()
    jobs = [(e, b, m) for e in SPEC["压测"] for b in (0, 1) for m in range(len(SPEC["模式"]))]
    run(jobs[0])
    ready = time.monotonic()
    print("控制复算完成", len(jobs), ready - start, flush=True)
    with ProcessPoolExecutor(max_workers=min(len(jobs), workers), mp_context=get_context("fork")) as pool:
        results = list(pool.map(run, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    records = [r for group in results for r in group[0]]
    samples = [r for group in results for r in group[1]]
    trades = {k: v for group in results for k, v in group[2].items()}
    grid = np.stack([r[3] for r in results])
    events = [r for group in results for r in group[4]]
    head = ["环境", "剔除", "模式"]
    columns = head + ["名单", "起始月"] + HEAD + ["后续笔数", "后续金额", "新增首单", "预算收紧", "重试"]
    require(
        len(records) == len(jobs) * len(STARTS) and all(len(r) == len(columns) for r in records),
        "年度账户字段缺失",
    )
    write_csv(OUTPUT / "accounts.csv", columns, records)
    write_csv(
        OUTPUT / "signals.csv",
        head
        + [
            "年份",
            "名单",
            "时点",
            "位置",
            "合约",
            "方向",
            "状态",
            "价格",
            "主动",
            "持仓量变化",
            "原准入",
            "新准入",
            "原一",
            "原二",
            "新一",
            "新二",
        ],
        events,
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
        for name in ["accounts.csv", "signals.csv", "windows.npz", "samples.npz", "trades.npz"]
    }
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "qualified").glob("*.npz")})
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "passed": int(grid[:, :, -2].sum()),
            "events": len(events),
            "prep": ready - start,
            "elapsed": time.monotonic() - start,
        },
    )
    print("完成", len(records), grid.shape, len(events), int(grid[:, :, -2].sum()), time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
