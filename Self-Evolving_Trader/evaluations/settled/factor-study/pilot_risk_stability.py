from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from pilot_bounded_exits import (
    CHANGE,
    FIRST,
    HEAD,
    KEYS,
    MODES,
    PARAMS,
    SOURCE,
    STAMPS,
    assemble,
    calculate,
    compare,
    plan,
)
from pilot_bounded_exits import OUTPUT as PRIOR
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "risk-stability-248"
PLAN = OUTPUT.with_suffix(".json")
KEY = "c54bfc9a4a659cac513522e5e975dd757c759f520b684efcd3b4983386a0ef71"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/bounded_exits.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        saved = read(proof)
        require(
            all(saved[k] == v for k, v in check.items())
            and all(digest(OUTPUT / k) == v for k, v in saved["files"].items()),
            "实验结果已变化",
        )
        return None
    return check


BASELINE = {}
CONTROL = {}


def evaluate(job):
    i, e, a, b = job
    route, cfg = plan(*job)
    results = []
    for label in SPEC["对照阶段"]:
        first = 0 if label == "全程" else FIRST[label]
        summary, _, _ = calculate(route, SOURCE[a], cfg, first, len(STAMPS), False)
        key = (e, a, b, label)
        if i == 0:
            require(summary[0] == 0, "控制账户失败")
            BASELINE[key] = summary
        changes = compare(BASELINE[key], summary)
        known = CONTROL.get((*job, label))
        if known is not None:
            require(
                known.状态 == summary[0]
                and known.结清 == summary[3]
                and abs(known.已结余额 - summary[4]) < 1e-6,
                "首次复核的账户结果发生变化",
            )
        results.append([*job, label, STAMPS[first], *MODES[i], *summary, *changes])
    return results


def main(workers):
    t = time.monotonic()
    meta = verified()
    if meta is None:
        return
    assemble()
    ranks = tab(PRIOR / "ranking.csv")
    selected = ranks[ranks.改善次数 == 4].编号.to_list()
    require(
        len(set(selected)) == len(selected) == SPEC["训练复核数"] and SPEC["主项"] in selected, "训练候选不符"
    )
    for row in tab(PRIOR / "accounts.csv").itertuples():
        CONTROL[row.编号, row.环境, row.名单, row.剔除, row.起始月] = row
    scenarios = [(e, a, b) for e in (0, 1) for a in (0, 1) for b in (0, 1)]
    results = [v for parameters in scenarios for v in evaluate((0, *parameters))]
    ready = time.monotonic()
    jobs = [(index, *combination) for index in selected for combination in scenarios]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results.extend(v for rows in pool.map(evaluate, jobs, chunksize=3) for v in rows)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    names = KEYS + PARAMS + HEAD + CHANGE
    require(all(len(row) == len(names) for row in results), "汇总字段不符")
    write_csv(OUTPUT / "results.csv", names, results)
    frame = tab(OUTPUT / "results.csv")
    report = []
    for idx in selected:
        rows = frame[frame.编号 == idx]
        main = rows[(rows.名单 == 0) & (rows.剔除 == 0)]
        require(len(main) == 4 and len(rows) == 16, "场景不齐")
        verified_rows = main.状态.eq(0).all()
        passed = int(main.全部改善.sum())
        strict = int(main.四项改善.sum())
        extra = rows.全部改善.sum()
        original = ranks[ranks.编号 == idx].iloc[0]
        report.append(
            [
                idx,
                original.最小净时薪变化,
                int(verified_rows),
                strict,
                passed,
                int(rows.四项改善.sum()),
                int(extra),
                int((main.净差 > 1e-7).sum()),
                int((rows.净差 > 1e-7).sum()),
                float(main.净差.min()) if verified_rows else None,
                int(main.连续.max()),
            ]
        )
    write_csv(
        OUTPUT / "checks.csv",
        [
            "编号",
            "训练最低增量",
            "核心完整",
            "四项通过",
            "七项通过",
            "扩展四项",
            "扩展七项",
            "核心增收",
            "扩展增收",
            "最低净差",
            "最长持续",
        ],
        report,
    )
    files = {k: digest(OUTPUT / k) for k in ("results.csv", "checks.csv")}
    counts = [sum(r[i] == 4 for r in report) for i in (3, 4, 7)]
    frozen(
        OUTPUT / "proof.json",
        {
            **meta,
            "files": files,
            "count": len(results),
            "passes": counts,
            "prep": ready - t,
            "elapsed": time.monotonic() - t,
        },
    )
    print("结果", len(results), counts, time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
