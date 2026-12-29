from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_exit_reserve import config
from pilot_holding_ledger import DATA, HOURS, RAW, setup
from pilot_holding_ledger import OUTPUT as PRIOR
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.profit_protection import protection, split_positions
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "floating-protection-209"
PLAN = OUTPUT.with_suffix(".json")
KEY = "5327cc502c6a4a6229bffc4b9956ffa86c7b604255d7cced3eb145d3cac11843"
SPEC = read(PLAN)["design"]
ACCOUNTS = {}
VERSIONS = np.array(SPEC["配置"])


def usable(job):
    return job[1] == SPEC["维护率"] and job[3] in SPEC["候选"] and job[4] == SPEC["隔夜规则"]


def prepare():
    setup()
    for r in tab(PRIOR / "holdings.csv").itertuples():
        job = r.环境, r.维护率, r.剔除, r.候选, r.隔夜规则, r.名单
        if usable(job):
            ACCOUNTS.setdefault(job, []).append(
                (r.入场, r.合约, r.净额, r.毛额, r.手续费, r.资金费, r.退出笔数, r.浮盈回吐)
            )


def evaluate(job):
    e, m, ban, model, _, alt = job
    settings = config(e, m, 0, 10.1)[0]
    data = []
    for (entry, orders), expected in zip(split_positions(RAW[job]), ACCOUNTS[job], strict=True):
        a = int(entry[0])
        b = int(orders[-1, 0])
        k, h, month = HOURS[alt][a // 3600]
        require(HOURS[alt][b // 3600][0] == k, "持仓跨年")
        tape = DATA[k]
        j = int(entry[1])
        asset = tape["symbols"][h, j]
        require(expected[0] == a and expected[1] == asset and expected[6] == len(orders), "持仓归属有误")
        step = tape["lots"][month, 0, j]
        args = (entry, orders, tape["clock"], tape["market"], tape["tape"], tape["mark"], step, settings)
        original = protection(*args, VERSIONS[0])
        np.testing.assert_allclose(original[:4], expected[2:6], atol=1e-6, rtol=0)
        for index, parameters in enumerate(VERSIONS):
            branch = protection(*args, parameters) if index else original
            delta = branch[0] - original[0]
            if branch[8] <= 1e-9:
                require(abs(delta) < 1e-6, "没有改变实际成交却产生差额")
                delta = 0.0
            require(
                abs(delta - (branch[1] - original[1]) + (branch[2] - original[2]) + (branch[3] - original[3]))
                < 1e-6,
                "差额核对失败",
            )
            row = [
                e,
                ban,
                model,
                alt,
                index,
                a,
                b,
                asset,
                int(np.sign(entry[2])),
                abs(entry[2]),
                entry[3],
                int(expected[7]),
                *original[:4],
                *branch[:4],
                *[int(v) if v >= 0 else None for v in branch[4:8]],
                branch[8],
                int(branch[9]),
                delta,
            ]
            data.append(row)
    return data


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "实验依据变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/profit_protection.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "复盘依据变化",
        )
        return
    prepare()
    jobs = sorted(ACCOUNTS)
    require(len(jobs) == 16, "账户数量异常")
    evaluate(jobs[0])
    active = time.monotonic()
    print("交易与资金费核平", len(jobs), active - start, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        groups = list(pool.map(evaluate, jobs))
    rows = [r for group in groups for r in group]
    head = [
        "环境",
        "剔除",
        "候选",
        "名单",
        "方案",
        "开仓",
        "原结束",
        "标的",
        "方向",
        "数量",
        "入场价",
        "原浮盈回吐",
        "原净额",
        "原毛额",
        "原手续费",
        "原资金费",
        "新净额",
        "新毛额",
        "新手续费",
        "新资金费",
        "首次具备",
        "首次触发",
        "预计时点",
        "实际成交",
        "提前数量",
        "新结束",
        "增量",
    ]
    require(
        all(len(r) == len(head) for r in rows)
        and len(rows) == len(VERSIONS) * sum(map(len, ACCOUNTS.values())),
        "汇总不全",
    )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    write_csv(OUTPUT / "effects.csv", head, rows)
    frozen(
        proof,
        {
            **meta,
            "files": {"effects.csv": digest(OUTPUT / "effects.csv")},
            "pairs": len(rows),
            "prep": active - start,
            "total": time.monotonic() - start,
        },
    )
    print("保护对照", len(rows), time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
