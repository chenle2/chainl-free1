from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_cash_rolling import COLS, summary
from pilot_exit_reserve import (
    BLOCKS,
    CACHE,
    CAL,
    CONFIGS,
    HEAD,
    INPUTS,
    ROLL,
    config,
    prepare,
)
from pilot_exit_reserve import OUTPUT as PRIOR
from pilot_leveraged_calendar import one, summarize
from pressure_audit import HOME, tab

from sim.entry_gate import adjust, evidence, pause_entry
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "ranked-entry-189"
PLAN = OUTPUT.with_suffix(".json")
KEY = "fcbf2dc57738a0765a6e904842ca67dbc53879bfb7dd6605347a6298fb7ed968"
SPEC = read(PLAN)["design"]
FEATURES = HOME / "opportunity-fit-178"
ORIGINAL = {}
CONTROLS = {}
CASES = []
STARTS = []
GATES = {}


def prepare_control(expected, date):
    prepare(expected)
    CASES.extend(s for s in CAL if s[1] >= date)
    first = int(CONFIGS[0][CASES[0][2]])
    STARTS.extend(s for s in ROLL if s[0] >= first)
    with np.load(PRIOR / "windows.npz", allow_pickle=False) as previous:
        known = previous["grid"]
        keep = previous["starts"][:, 0] >= first
        np.testing.assert_array_equal(previous["starts"][keep], np.array([r[:2] for r in STARTS]))
        for i, job in enumerate(previous["jobs"]):
            ORIGINAL[tuple(job)] = known[i, keep]
    for row in tab(PRIOR / "months.csv").itertuples():
        CONTROLS[row.环境, row.维护率, row.配置, row.清仓阈值, row.剔除, row.名单, row.月份] = row


def prepare_signals():
    prepare_control(read(PLAN)["inputs"][str(CACHE / "proof.json")], SPEC["开始"])
    with np.load(FEATURES / "predictions.npz", allow_pickle=False) as z:
        clock = z["clock"]
        score = z["scores"]
        enabled = z["eligible"]
        safe = z["safe"]
    for key, info in BLOCKS.items():
        ids = np.searchsorted(clock, info["clock"])
        np.testing.assert_array_equal(clock[ids], info["clock"])
        alt = key[1]
        args = (score[:, alt][:, ids], enabled[alt, ids], safe[alt, ids], info["symbols"])
        signals = evidence(*args, SPEC["最低宽度"], SPEC["入场分位"])
        mid = len(ids) // 2
        cuts = evidence(args[0][:, :mid], *(v[:mid] for v in args[1:]), SPEC["最低宽度"], SPEC["入场分位"])
        for j, flag in enumerate(signals):
            np.testing.assert_array_equal(flag[:mid], cuts[j])
            for delay in (15, 18):
                base = INPUTS[delay, 0, key]
                GATES[key, delay, j] = pause_entry(base[6], flag, j)
    require(len(CASES) == 46 and len(STARTS) == 1418, "评估日期不足")


def compare(job, arm):
    env, mm, pair, limit, _ban, mode = job
    cfg = config(env, mm, pair, limit)[0]
    fixed = job[:5]
    rows = []
    statements = []
    for alt, label, a, b, scope in CASES:
        flag, fail, ledger, state = one((a, b), alt, arm, cfg, scope)
        values = summarize(CONFIGS[alt][a], ledger, state, flag, fail)
        if not mode:
            ref = CONTROLS[(*fixed, alt, label)]
            require(
                flag == ref.状态
                and values[8] == ref.达标天数
                and values[9] == ref.最长连续
                and (flag or abs(ref.结算收益 - values[5]) < 1e-6),
                "延迟控制组不一致",
            )
        rows.append([*job, alt, label, *values])
        statements.append(np.pad(ledger, ((0, 31 - len(ledger)), (0, 0)), constant_values=np.nan))
    rolling = np.empty((len(STARTS), len(COLS)))
    for i, (_, alt, a, b, scope) in enumerate(STARTS):
        flag, fail, ledger, state = one((a, b), alt, arm, cfg, scope)
        rolling[i] = summary(ledger, flag, fail, state[4])
    if not mode:
        np.testing.assert_array_equal(rolling, ORIGINAL[fixed])
    return rows, np.stack(statements), rolling


def run(job):
    e, mm, pair, limit, ban, mode = job
    cfg = config(e, mm, pair, limit)[0]
    delay = int(cfg[8])
    for key in BLOCKS:
        data = INPUTS[delay, 10 if ban else 0, key]
        gate = GATES[key, delay, mode]
        INPUTS[delay, 189, key] = (*data[:7], adjust(data[7], gate))
    return compare(job, 189)


def settings():
    cases = []
    for e in SPEC["环境"]:
        for m in SPEC["维护率"]:
            for pair in SPEC["配置"]:
                for v in SPEC["退出"]:
                    for ban in (0, 1):
                        if ban and (m != 0.05 or pair != SPEC["主配置"]):
                            continue
                        extended = m == 0.05 and pair == SPEC["主配置"]
                        for mode in range(len(SPEC["策略"])):
                            if extended or mode in SPEC["全检"]:
                                cases.append((e, m, pair, v, ban, mode))
    return cases


def save_results(where, jobs, runs, first, collected):
    where.mkdir(exist_ok=True, parents=True)
    rows = [r for record in runs for r in record[0]]
    header = ["环境", "维护率", "配置", "退出线", "排除", "方案", "名单", "月份"] + HEAD
    require(rows and all(len(r) == len(header) for r in rows), "报表字段不同")
    write_csv(where / "months.csv", header, rows)
    values = np.stack([r[2] for r in runs])
    np.savez_compressed(
        where / "windows.npz", grid=values, jobs=np.array(jobs), starts=np.array([r[:2] for r in STARTS])
    )
    np.savez_compressed(where / "daily.npz", ledger=np.concatenate([r[1] for r in runs]))
    files = {k: digest(where / k) for k in ("months.csv", "windows.npz", "daily.npz")}
    return {
        "files": files,
        "jobs": len(jobs),
        "periods": len(STARTS),
        "passed": int(values[:, :, -1].sum()),
        "prep": collected - first,
        "work": time.monotonic() - collected,
    }


def main(workers):
    first = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "冻结数据变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/entry_gate.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / f) == v for f, v in old["files"].items()),
            "已保存证据有变化",
        )
        print("已复核")
        return
    prepare_signals()
    jobs = settings()
    run(jobs[0])
    launch = time.monotonic()
    print("对照", len(jobs), launch - first, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        result = list(pool.map(run, jobs))
    stored = save_results(OUTPUT, jobs, result, first, launch)
    gates = {f"{k[0]}-{k[1]}-{delay}-{mode}": bits for (k, delay, mode), bits in GATES.items()}
    np.savez_compressed(OUTPUT / "pauses.npz", **gates)
    stored["files"]["pauses.npz"] = digest(OUTPUT / "pauses.npz")
    frozen(proof, {**stored, **meta})
    print("滚动", stored["periods"], "通过", stored["passed"], time.monotonic() - first)


if __name__ == "__main__":
    main(int(sys.argv[1]))
