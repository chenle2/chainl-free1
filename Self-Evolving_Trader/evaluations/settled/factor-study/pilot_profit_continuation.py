from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_bounded_exits import (
    CHANGE,
    FIRST,
    HEAD,
    SOURCE,
    STAMPS,
    assemble,
    compare,
    plan,
)
from pilot_candidate_recheck import OUTPUT as PRIOR
from pilot_risk_stability import OUTPUT as MORE
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.profit_continuation import measure
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.risk_paths import summary

OUTPUT = HOME / "profit-continuation-250"
PLAN = OUTPUT.with_suffix(".json")
KEY = "a5f2b037c2b593958518fcaaeac9702ba83ef8757696e6556f044174bc645cd3"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {
        "plan": KEY,
        "script": digest(Path(__file__)),
        "model": digest(Path("sim/profit_continuation.py")),
    }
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


CONTROL = {}
HEADER = ["编号", "环境", "名单", "剔除", "规则", "起点"]
EXTRA = ["盘中过线", "过线未落地", "触发利润", "延长持有", "延长未落地", "双达标最长潜在连续", "总延长分钟"]


def collect():
    assemble()
    for row in tab(MORE / "results.csv").itertuples():
        if row.编号 in SPEC["控制"]:
            CONTROL[row.编号, row.环境, row.名单, row.剔除, row.起始月] = row


def signature(data, details):
    days = data[data[:, 1] > 0]
    trace = details[: len(days)]
    success = (days[:, 13] >= 10) & (days[:, 19] >= 10)
    reached = trace[:, 0] >= 10
    delayed = trace[:, 6] > 0
    minutes = np.where(delayed & (trace[:, 7] > 0), trace[:, 7] - trace[:, 2], 0.0)
    longest = 0
    length = 0
    for value in reached:
        length = (length + 1) if value else 0
        longest = max(longest, length)
    return [
        int(reached.sum()),
        int((reached & ~success).sum()),
        int((trace[:, 2] > 0).sum()),
        int(delayed.sum()),
        int((delayed & ~success).sum()),
        longest,
        int(minutes.sum() // 60),
    ]


def run(job):
    i, e, a, b, mode = job
    route, cfg = plan(i, e, a, b)
    out = []
    logs = {}
    protection = np.array(SPEC["触发"][mode], dtype=float)
    for label, j in [("全程", 0), ("2026-01", FIRST["2026-01"])]:
        save = not a and not b
        results = measure(route, SOURCE[a], cfg, j, len(STAMPS), save, protection, SPEC["窗口"])
        code, stamp, days, state, orders, detail = results
        record = summary(code, stamp, days, state, route.calendar[j:], cfg, SPEC["日目标"])
        events = signature(days, detail)
        if not mode:
            old = CONTROL[i, e, a, b, label]
            require(
                code == old.状态
                and int(old.结清) == record[3]
                and abs(old.已结余额 - record[4]) < 1e-6
                and old.连续 == record[20],
                "原版账户未复现",
            )
        if save:
            first = STAMPS[j]
            at = orders[orders[:, 6] == 0, 0]
            start = detail[((at - first) // 86400).astype(int), 2]
            require(not ((start > 0) & (at >= start)).any(), "止盈触发后出现新增仓位")
            logs[label] = (days, detail)
        out.append([*job, label, *record, *events])
    return out, logs


def main(workers):
    t = time.monotonic()
    meta = verified()
    if meta is None:
        return
    collect()
    cases = [
        (i, e, a, b, m)
        for i in SPEC["控制"]
        for e in SPEC["环境"]
        for a in (0, 1)
        for b in (0, 1)
        for m in range(len(SPEC["触发"]))
    ]
    check = run(cases[0])
    ready = time.monotonic()
    print("复算原账户", len(cases), ready - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        result = list(pool.map(run, cases, chunksize=3))
    np.testing.assert_array_equal(check[1]["全程"][0], result[0][1]["全程"][0])
    original = {}
    rows = []
    samples = {}
    paths = {}
    certified = np.load(PRIOR / "samples.npz", allow_pickle=False)
    for job, (batch, logs) in zip(cases, result, strict=True):
        i, e, _a, _b, m = job
        for row in batch:
            key = (*job[:4], row[5])
            if not m:
                original[key] = row[6 : 6 + len(HEAD)]
            before = original[key]
            base = original[(0, *key[1:])]
            if base[0] or before[0]:
                delta = [None] * len(CHANGE)
                self_delta = None
            else:
                delta = compare(base, row[6 : 6 + len(HEAD)])
                self_delta = None if row[6] else row[11] - before[5]
            rows.append([*row, *delta, self_delta])
        for label, (ledger, trace) in logs.items():
            key = f"{i}-{e}-{m}-{label}"
            if m == 0 and f"{i}-{e}-{label}" in certified:
                np.testing.assert_array_equal(ledger, certified[f"{i}-{e}-{label}"])
            samples[key] = ledger
            paths[key] = trace
    certified.close()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    columns = HEADER + HEAD + EXTRA + CHANGE + ["自身增量"]
    require(all(len(r) == len(columns) for r in rows), "输出宽度异常")
    write_csv(OUTPUT / "accounts.csv", columns, rows)
    np.savez_compressed(OUTPUT / "paths.npz", **paths)
    np.savez_compressed(OUTPUT / "days.npz", **samples)
    files = {name: digest(OUTPUT / name) for name in ("accounts.csv", "paths.npz", "days.npz")}
    frozen(
        OUTPUT / "proof.json",
        {
            **meta,
            "files": files,
            "records": len(rows),
            "passed": sum(int(row[27] or 0) for row in rows),
            "prep": ready - t,
            "elapsed": time.monotonic() - t,
        },
    )
    print("完成", len(rows), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
