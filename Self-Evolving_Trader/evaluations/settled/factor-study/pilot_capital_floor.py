from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_boundary_liquidity import INDICATORS, prepare
from pilot_boundary_liquidity import OUTPUT as PRIOR
from pilot_breadth_exit import YEARS
from pilot_continuous_capital import account, schedule, settings
from pilot_exit_reserve import BLOCKS, CONFIGS, INPUTS
from pressure_audit import HOME, tab

from sim.boundary_liquidity import boundary_plan
from sim.capital_floor import minimum_budget, trapped
from sim.continuous_cash import score_days
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "start-dependence-193"
PLAN = OUTPUT.with_suffix(".json")
KEY = "73b9a05bee06def9a75935d6142041bdb0a68bac391337870a4d3bd4349e067f"
SPEC = read(PLAN)["design"]
BUDGET = {}
PREVIOUS = {}
START = []
COLS = []


def initialize():
    prepare()
    days = CONFIGS[0]
    nodes = days + SPEC["时区"]
    anchors = np.flatnonzero(nodes % 86400 == 0)
    anchors = anchors[anchors + 24 <= len(days)]
    first, end = int(anchors[0]), int(anchors[-1]) + 24
    keys = (*YEARS[1:4], (2026, 0))
    values = np.concatenate(
        [
            minimum_budget(BLOCKS[k]["ranges"], BLOCKS[k]["lots"], BLOCKS[k]["clock"], SPEC["最低缓冲"])
            for k in keys
        ]
    )
    per_day = values[first:end].reshape(-1, 24).min(1)
    BUDGET["floor"] = np.minimum.accumulate(per_day[::-1])[::-1]
    for env in SPEC["环境"]:
        delay = 15 if env == 0 else 18
        active = np.concatenate([np.any(INPUTS[delay, 0, k][6] != 0, axis=1) for k in keys])
        BUDGET[env] = active[first:end].reshape(-1, 24).sum(1)
    for index, a in enumerate(anchors):
        if (
            int(str(np.datetime64("1970-01-01") + np.timedelta64(int(nodes[a] // 86400), "D"))[:4])
            != SPEC["年份"]
        ):
            continue
        START.append((index, int(a), end, schedule(0, a, end)))
    require(len(START) == 364, "启动日期数量不符")
    earlier = tab(PRIOR / "accounts.csv")
    COLS.extend(earlier.columns[10:])
    for r in earlier.itertuples():
        if (
            r.政策 == SPEC["退出政策"]
            and r.名单 == 0
            and r.剔除 == 0
            and r.维护率 == SPEC["维护率"]
            and r.日损模式 == 1
            and r.复投率 == 0.5
            and r.退出线 == 10.1
            and r.配置 in (0, 3)
        ):
            PREVIOUS[r.环境, 1.2 if r.配置 == 0 else 1.8, r.起点] = r


def staging(env, scale):
    args = settings((env, SPEC["维护率"], 3, SPEC["提现线"], 0, SPEC["复投"], SPEC["保证金规则"]))
    args[2] = 0.6 * round(scale / 0.6)
    delay = int(args[8])
    for key in BLOCKS:
        raw = INPUTS[delay, 0, key]
        choices, allowed, _ = boundary_plan(
            raw[6], raw[7], INDICATORS[key, delay, 0], args[2] * args[0], SPEC["退出政策"]
        )
        INPUTS[delay, 193, key] = (*raw[:6], choices, allowed)
    return args


def run(job):
    env, scale, lo, hi = job
    cfg = staging(env, scale)
    rows = []
    records = []
    for index, a, end, ranges in START[lo:hi]:
        stamp = int(CONFIGS[0][a])
        status, when, ledger, state = account(cfg, 1, 193, 0, a, end, ranges)
        metrics = score_days(stamp, ledger, state, SPEC["初始"], status, when, SPEC["日目标"], [])
        ref = PREVIOUS.get((env, scale, stamp))
        if ref is not None:
            require(
                status == ref.状态 and abs(metrics[5] - ref.已结净额) < 1e-6 and metrics[15] == ref.最长连续,
                "不同起点续接错误",
            )
        count = metrics[2]
        floor = BUDGET["floor"][index : index + count]
        signals = BUDGET[env][index : index + count]
        crossing, n, attempts, gap = trapped(
            ledger[:count], floor, signals, SPEC["初始"], SPEC["复投"], cfg[2]
        )
        samples = []
        for length in (30, 365):
            if count < length:
                samples.extend([None, None])
            else:
                samples.extend([ledger[length - 1, 1], float(ledger[:length, 1].min())])
        rows.append(
            [
                env,
                scale,
                int(ref is not None),
                *metrics,
                *samples,
                stamp + crossing * 86400 if crossing >= 0 else None,
                n,
                attempts,
                gap,
            ]
        )
        if index == 0 or metrics[17]:
            records.append((f"{env}-{scale}-{stamp}", ledger))
    return rows, records


def main(workers):
    begin = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()), "输入变化"
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/capital_floor.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "结果变化",
        )
        return
    initialize()
    run((0, 1.8, 0, 1))
    jobs = [(e, l, k, k + 14) for e in SPEC["环境"] for l in SPEC["名义"] for k in range(0, len(START), 14)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results = list(pool.map(run, jobs))
    rows = [r for group, _ in results for r in group]
    head = [
        "环境",
        "名义上限",
        "控制",
        *COLS,
        *[
            "前30余额",
            "前30最低",
            "首年余额",
            "首年最低",
            "最低预算失守",
            "后续目标数",
            "交易金额不足次数",
            "需要补足",
        ],
    ]
    require(len(rows) == 6 * len(START) and all(len(r) == len(head) for r in rows), "范围不符")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    write_csv(OUTPUT / "accounts.csv", head, rows)
    np.savez_compressed(
        OUTPUT / "examples.npz", floor=BUDGET["floor"], **dict(r for _, entries in results for r in entries)
    )
    files = {f: digest(OUTPUT / f) for f in ("accounts.csv", "examples.npz")}
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "rows": len(rows),
            "matched": sum(r[2] for r in rows),
            "elapsed": time.monotonic() - begin,
        },
    )
    print("起点", len(rows), sum(r[2] for r in rows), time.monotonic() - begin)


if __name__ == "__main__":
    main(int(sys.argv[1]))
