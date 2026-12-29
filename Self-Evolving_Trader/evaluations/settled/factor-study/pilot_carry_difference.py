from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_continuous_capital import schedule
from pilot_overnight import CANDIDATES, CODES, CONFIGS, INPUTS, initialize, routes
from pilot_overnight import OUTPUT as PRIOR
from pressure_audit import HOME

from sim.carry_difference import trace_difference
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.overnight_cash import overnight
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "carry-effect-206"
PLAN = OUTPUT.with_suffix(".json")
KEY = "15689f29298048f1bc30f863d6a21b45cfc697a7d691428954d820066b8e1cc5"
SPEC = read(PLAN)["design"]
HISTORY = {}
PERIODS = []


def prepare():
    initialize()
    with np.load(PRIOR / "days.npz", allow_pickle=False) as original:
        ledger = original["ledger"]
        for i, (e, m, b, n, k) in enumerate(original["jobs"]):
            if m == SPEC["维护率"] and not k:
                HISTORY[e, b, n] = ledger[i, 0]
    require(
        len(HISTORY) == 8 and all((day[:, 1] > 0).all() for day in HISTORY.values()), "原始连续记录未完全结清"
    )
    first = int(np.searchsorted(CONFIGS[0], SPEC["起点"]))
    for i in range(1452):
        h = first + i * 24
        PERIODS.append((i, int(CONFIGS[0][h]), schedule(0, h, h + 48)))


def record(settings, start, cash, active, parts, mode):
    state = np.array([cash, cash, 0.0, cash, 0.0, cash, cash, 0.0])
    days = np.zeros((2, 23))
    days[:, 11] = np.inf
    trace = np.zeros((512, 10))
    day = (start + SPEC["时区"]) // 86400
    for key, a, b in parts:
        args = INPUTS[int(settings[8]), 200, key]
        code, h, minute = overnight(*args, settings, a, b, state, day, days, active, mode, trace)
        if code:
            return code, int(args[0][h] + minute * 60), None
    require(
        abs(days[1, 1] - state[0]) < 1e-7 and abs(trace[:, 4].sum() - days[:, 3].sum()) < 1e-7,
        "逐笔退出未核平",
    )
    return 0, None, (days, trace[: int(state[7])].copy())


def batch(job):
    e, ban, version, fresh = job
    candidate = CANDIDATES[version]
    cfg = routes(e, SPEC["维护率"], ban, 1, candidate, CODES)
    active = CODES[0, ban][candidate] >= 0
    records = []
    gaps = []
    for i, t, parts in PERIODS:
        base = HISTORY[e, ban, version][i : i + 2]
        initial = SPEC["初始"] if fresh else base[0, 0]
        window = active[i : i + 2]
        status, issue, baseline = record(cfg, t, initial, window, parts, 0)
        if not fresh:
            require(status == 0, "主路径基准未结清")
            np.testing.assert_allclose(baseline[0], base, atol=1e-7, rtol=0)
        for mode in (1, 2, 3):
            key = [*job, mode, i % 2, t, initial]
            flag, fail, trial = record(cfg, t, initial, window, parts, mode)
            if flag or status:
                gaps.append([*key, status, issue, flag, fail])
                continue
            values = trace_difference(baseline, trial, initial, SPEC["日额"])
            records.append([*key, *values])
    return records, gaps


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "验证依据变化",
    )
    cert = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/carry_difference.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        prev = read(proof)
        require(
            all(prev[k] == v for k, v in cert.items())
            and all(digest(OUTPUT / f) == v for f, v in prev["files"].items()),
            "账本变化",
        )
        return
    prepare()
    jobs = [(e, b, v, r) for e in SPEC["环境"] for b in (0, 1) for v in SPEC["候选"] for r in (0, 1)]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        results = list(pool.map(batch, jobs))
    records = [r for v in results for r in v[0]]
    gaps = [r for v in results for r in v[1]]
    key = ["环境", "剔除", "候选", "重启", "规则", "相位", "日期", "本金"]
    labels = [
        "改变",
        "隔夜名义",
        "持仓数量",
        "原始净额",
        "调整净额",
        "净变化",
        "毛额变化",
        "手续费变化",
        "资金费变化",
        "首日现金变化",
        "次日现金变化",
        "首日权益变化",
        "次日权益变化",
        "次日开仓变化",
        "原同时达标",
        "新同时达标",
        "原最差日",
        "新最差日",
        "原次日开仓",
        "新次日开仓",
        "原次日开仓额",
        "新次日开仓额",
    ]
    require(
        len(records) + len(gaps) == len(jobs) * len(PERIODS) * 3
        and all(len(row) == len(key) + len(labels) for row in records),
        "重放记录未核对",
    )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    write_csv(OUTPUT / "effects.csv", key + labels, records)
    write_csv(OUTPUT / "gaps.csv", key + ["基准状态", "基准失败", "新状态", "新失败"], gaps)
    files = {k: digest(OUTPUT / k) for k in ("effects.csv", "gaps.csv")}
    frozen(
        proof,
        {**cert, "files": files, "rows": len(records), "gaps": len(gaps), "elapsed": time.monotonic() - t},
    )
    print("隔夜行为", len(records), len(gaps), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
