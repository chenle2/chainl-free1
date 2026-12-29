from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_boundary_liquidity import SPEC as DEPTH
from pilot_cash_rolling import COLS, summary
from pilot_cash_router import (
    BLOCKS,
    CONFIGS,
    DATE,
    FLOOR,
    INPUTS,
    ROLL,
    STARTS,
    TARGET,
    load_variables,
)
from pilot_cash_router import OUTPUT as PRIOR
from pilot_continuous_capital import account, schedule, settings
from pressure_audit import HOME, tab

from sim.boundary_liquidity import boundary_plan, predicted_depth
from sim.capital_floor import trapped
from sim.continuous_cash import score_days
from sim.feedback import require
from sim.flow_reversal import reserve_hours, reversal, splice
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.reference_selection import routed_signals
from sim.regime_observation import digest

OUTPUT = HOME / "flow-reversal-203"
PLAN = OUTPUT.with_suffix(".json")
KEY = "838821764fff816559f272c965d35819dfef596f4cd27aa48071c5cfe54ccd60"
SPEC = read(PLAN)["design"]
CONTEXT = HOME / "positions-54"
INTENTS = {}
ALTERNATIVES = {}
BASE = {}
INDICATORS = {}
ORIGINAL = {}
PREVIOUS = {}
HEAD = []
DAILY = {}
DATES = {}


def calendar():
    load_variables()
    with np.load(PRIOR / "evidence.npz", allow_pickle=False) as known:
        for alt in (0, 1):
            for ban in (0, 1):
                DATES[alt, ban] = known[f"{alt}-{ban}-choices"][:2]
    with np.load(PRIOR / "windows.npz", allow_pickle=False) as old:
        window = old["grid"]
        np.testing.assert_array_equal(old["starts"], np.array([r[:2] for r in ROLL]))
        for i, (e, mm, b, rule, policy) in enumerate(old["jobs"]):
            if policy <= 1 and rule == 1 and mm == 0.05:
                ORIGINAL[int(e), int(b), int(policy)] = window[i]
    historical = tab(PRIOR / "accounts.csv")
    HEAD.extend(historical.columns[7:-4])
    for r in historical.itertuples():
        if r.方案 <= 1 and r.日损模式 == 1 and r.维护率 == 0.05:
            PREVIOUS[r.环境, r.剔除, r.方案, r.名单, r.起始月] = r
    for alt, label, a, _, _, _ in STARTS:
        if label != "全程":
            continue
        DAILY[alt] = [
            (a + j * 24, a + j * 24 + 24, schedule(alt, a + j * 24, a + j * 24 + 24))
            for j in range(len(DATE[alt]))
        ]


def market_input(key, s):
    file = CONTEXT / f"{key[0]}-{key[1]}.npz"
    require(digest(file) == read(CONTEXT / "proof.json")["files"][file.name], "持仓因子摘要变化")
    with np.load(file, allow_pickle=False) as old:
        np.testing.assert_array_equal(old["clock"], s["clock"])
        np.testing.assert_array_equal(old["symbols"], s["symbols"][s["ranges"][:, 0]])
        factors = old["factors"]
    signals = []
    details = []
    for a, b in s["ranges"]:
        args = (s["tape"][a:b], s["mark"][a:b], s["market"][a:b, :, 5] > 0, s["blocked"][a:b], factors[a:b])
        result = reversal(*args, SPEC)
        mid = (b - a) // 2
        check = reversal(*(v[:mid] for v in args), SPEC)
        for full, earlier in zip(result, check, strict=True):
            np.testing.assert_array_equal(full[:mid], earlier)
        signals.append(result[0])
        scores = result[1]
        flow = result[3]
        change = result[2]
        direction = result[0][:, 0]
        idx = np.flatnonzero(direction)
        for k in idx:
            j = abs(direction[k]) - 1
            details.append(
                [
                    *key,
                    int(s["clock"][a + k]),
                    s["symbols"][a + k, j],
                    int(np.sign(direction[k])),
                    float(scores[k, j]),
                    float(change[k, j]),
                    float(flow[k, j]),
                    float(factors[a + k, j, 1]),
                ]
            )
    INDICATORS[key] = details
    return np.concatenate(signals)


def proposals(key, s):
    paths = market_input(key, s)
    INTENTS[key] = paths
    for e in SPEC["环境"]:
        for ban in (0, 1):
            alt = key[1]
            original = INPUTS[15 if e == 0 else 18, 0, key]
            labels = DATES[alt, ban]
            slots = routed_signals(s["clock"], DATE[alt], labels[0], TARGET[alt, ban][:, e], SPEC["偏移"])
            d = (s["clock"] - DATE[alt][0]) // 86400
            day = (d >= 0) & (d < len(DATE[alt]))
            paused = np.zeros(len(d), dtype=bool)
            paused[day] = labels[1, d[day]] < 0
            BASE[key, e, ban] = (slots, original[7], paused)
    for k in range(len(SPEC["方案"])):
        chosen = paths[:, k].copy()
        for ban in (0, 1):
            series = chosen.copy()
            if ban:
                i = np.flatnonzero(series)
                denied = s["symbols"][i, abs(series[i]) - 1] == SPEC["剔除"]
                series[i[denied]] = 0
            selected, enter = reserve_hours(s["clock"], s["ranges"], series, SPEC["偏移"], SPEC["持有"])
            raw = s["allowed-15-0"] * enter[:, None]
            liquidity = predicted_depth(
                s["clock"], s["ranges"], s["tape"], s["symbols"], s["lots"], selected, DEPTH
            )
            targets, permits, _ = boundary_plan(selected, raw, liquidity, 96.0, 5)
            ALTERNATIVES[key, k, ban] = targets, permits


def allocation(env, ban, mode):
    cfg = settings((env, 0.05, 0, 10.1, ban, 0.5, 1))
    lag = int(cfg[8])
    for key in BLOCKS:
        base = INPUTS[lag, 0, key]
        initial, permit, paused = BASE[key, env, ban]
        if mode == 0:
            targets, allowed = initial, permit
        elif mode == 1:
            targets = np.where(paused[:, None], 0, initial)
            allowed = permit
        else:
            k, kind = divmod(mode - 2, 2)
            chosen, ok = ALTERNATIVES[key, k, ban]
            targets, allowed = splice(initial, permit, chosen, ok, paused, kind == 0)
        targets.setflags(write=False)
        allowed.setflags(write=False)
        INPUTS[lag, 203, key] = (*base[:6], targets, allowed)
    return cfg


def run(job):
    env, ban, mode = job
    cfg = allocation(*job)
    monthly = []
    primary = []
    daily = []
    for alt, label, a, b, scope, months in STARTS:
        start = int(CONFIGS[alt][a])
        fail, stamp, ledger, cash = account(cfg, 1, 203, alt, a, b, scope)
        summary_row = score_days(start, ledger, cash, 80.0, fail, stamp, 10.0, months)
        if mode in (0, 1):
            ref = PREVIOUS[env, ban, mode, alt, label]
            require(
                ref.状态 == fail
                and ref.最长连续 == summary_row[15]
                and abs(ref.已结净额 - summary_row[5]) < 1e-6,
                "原始资金序列变化",
            )
        i = int(np.searchsorted(DATE[alt], start))
        n = summary_row[2]
        crossed = trapped(ledger[:n], FLOOR[alt][i : i + n], np.zeros(n), 80, 0.5, cfg[2])[0]
        original_pause = DATES[alt, ban][1, i : i + n] < 0
        monthly.append(
            [
                *job,
                alt,
                label,
                *summary_row,
                int(crossed >= 0),
                int((original_pause & (ledger[:n, 5] > 0)).sum()),
            ]
        )
        if label == "全程":
            primary.append(ledger)
            if mode >= 2 and mode % 2 == 0:
                fixed = np.zeros((len(DAILY[alt]), 6))
                for k, (a_, b_, pieces_) in enumerate(DAILY[alt]):
                    code, _, one, _ = account(cfg, 1, 203, alt, a_, b_, pieces_)
                    fixed[k] = [
                        code,
                        one[0, 5],
                        one[0, 13] if not code else np.nan,
                        one[0, 3],
                        one[0, 4],
                        one[0, 9],
                    ]
                daily.append(fixed)
        if summary_row[17] or summary_row[18]:
            folder = OUTPUT / "qualified"
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / ("-".join(map(str, (*job, alt, label))) + ".npz"), ledger=ledger)
    grid = np.empty((len(ROLL), len(COLS)))
    for i, (_, alt, a, b, scope) in enumerate(ROLL):
        flag, fail, ledger, state = account(cfg, 1, 203, alt, a, b, scope)
        grid[i] = summary(ledger, flag, fail, state[4])
    if mode in (0, 1):
        np.testing.assert_array_equal(grid, ORIGINAL[job])
    return monthly, primary, grid, daily


def main(workers):
    begin = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "计划依据变化",
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/flow_reversal.py"))}
    if proof.exists():
        known = read(proof)
        require(
            all(known[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / f) == v for f, v in known["files"].items()),
            "结果变化",
        )
        return
    calendar()
    for key, block in BLOCKS.items():
        proposals(key, block)
    jobs = [(e, b, mode) for e in SPEC["环境"] for b in (0, 1) for mode in range(2 + len(SPEC["方案"]) * 2)]
    for mode in range(3):
        run((0, 0, mode))
    start = time.monotonic()
    print("两组基准及新时序已核对", len(jobs), start - begin, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        result = list(pool.map(run, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = [row for packed in result for row in packed[0]]
    fields = ["环境", "剔除", "方案", "名单", "起始月"] + HEAD + ["低于交易额", "原暂停时成交日"]
    require(len(rows) == len(STARTS) * len(jobs) and all(len(r) == len(fields) for r in rows), "汇总字段错误")
    write_csv(OUTPUT / "accounts.csv", fields, rows)
    write_csv(
        OUTPUT / "intents.csv",
        ["年份", "名单", "时点", "合约", "方向", "相对变化", "盘初价格", "盘初主动", "持仓变化"],
        [r for values in INDICATORS.values() for r in values],
    )
    grid = np.stack([r[2] for r in result])
    require(grid.shape == (len(jobs), len(ROLL), len(COLS)), "窗口索引不符")
    np.savez_compressed(
        OUTPUT / "windows.npz", grid=grid, jobs=np.array(jobs), starts=np.array([r[:2] for r in ROLL])
    )
    daily = [(job, r[3]) for job, r in zip(jobs, result, strict=True) if r[3]]
    np.savez_compressed(
        OUTPUT / "examples.npz",
        jobs=np.array(jobs),
        ledger=np.array([v[1] for v in result]),
        daily=np.array([r for _, r in daily]),
        profiles=np.array([j for j, _ in daily]),
    )
    np.savez_compressed(OUTPUT / "signals.npz", **{f"{k[0]}-{k[1]}": v for k, v in INTENTS.items()})
    files = {
        name: digest(OUTPUT / name)
        for name in ["windows.npz", "accounts.csv", "examples.npz", "signals.npz", "intents.csv"]
    }
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "qualified").glob("*.npz")})
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "accounts": len(rows),
            "passed": int(grid[:, :, -1].sum()),
            "prep": start - begin,
            "total": time.monotonic() - begin,
        },
    )
    print("独立资金路径", len(rows), "滚动通过", int(grid[:, :, -1].sum()), time.monotonic() - begin)


if __name__ == "__main__":
    main(int(sys.argv[1]))
