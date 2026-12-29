from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import DATA, YEARS
from pilot_leveraged_calendar import (
    CALENDAR,
    CONFIGS,
    SPANS,
    combinations,
    one,
    parameters,
    setup,
)
from pilot_leveraged_calendar import OUTPUT as PRIOR
from pressure_audit import HOME, tab

from sim.calendar_windows import pieces
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "cash-rolling-171"
PLAN = OUTPUT.with_suffix(".json")
KEY = "464d22d234a58f886753dda8f670d58f2604258d00ecb25db7008dc339f76e6d"
SPEC = read(PLAN)["design"]
PERIODS = []
STARTS = {}
COLS = [
    "状态",
    "结清日",
    "达标日",
    "最长连续",
    "连续开始偏移",
    "整窗收益",
    "最差日",
    "最好日",
    "最大回撤",
    "目标缺口",
    "开仓",
    "手续费",
    "资金费",
    "失败时点",
    "达标",
]


def enumerate_periods():
    high = SPEC["天数"] * 24
    require(high == 720, "窗口长度变化")
    for alt in (0, 1):
        keys = (*YEARS[1:4], (2026, alt))
        widths = [len(DATA[k].clock) for k in keys]
        hour = CONFIGS[alt]
        for a in np.flatnonzero((hour + SPEC["时区"] * 3600) % 86400 == 0):
            b = int(a + high)
            if b > len(hour):
                break
            take = [(keys[i], left, right) for i, left, right in pieces(widths, int(a), b)]
            if alt and take[-1][0][0] < 2026:
                continue
            PERIODS.append((alt, int(a), b, take, int(hour[a])))


def verify_original(job, cfg):
    key = (*job, 0, "2026-03")
    original = STARTS[key]
    label, a, b = next(parts for parts in CALENDAR[0] if parts[0] == "2026-03")
    err, _, rows, _ = one((a, b), 0, job[0], cfg, SPANS[0, label])
    require(err == int(original.状态), "控制窗口状态不符")
    if err == 0:
        require(abs(rows[:, 13].sum() - original.结算收益) < 1e-6, "月度结算变化")


def summary(rows, reason, failure, drawdown):
    valid = rows[:, 1] > 0
    values = rows[valid, 13]
    reach = values >= SPEC["日净额"]
    count = 0
    longest = 0
    index = -1
    for i, ok in enumerate(reach):
        count = count + 1 if ok else 0
        if count > longest:
            index = i + 1 - count
            longest = count
    full = not reason and len(values) == SPEC["天数"]
    return [
        reason,
        len(values),
        reach.sum(),
        longest,
        index,
        values.sum() if full else np.nan,
        values.min() if len(values) else np.nan,
        values.max() if len(values) else np.nan,
        drawdown * 100 if full else np.nan,
        np.maximum(SPEC["日净额"] - values, 0.0).sum() if full else np.nan,
        rows[:, 5].sum(),
        rows[:, 3].sum(),
        rows[:, 4].sum(),
        failure,
        int(full and bool(reach.all())),
    ]


def batch(job):
    cfg = parameters(job[1], job[2], job[3], job[4], job[5])
    verify_original(job, cfg)
    values = np.empty((len(PERIODS), len(COLS)))
    example = []
    retained = []
    observed = (date.fromisoformat(SPEC["主起点"]) - date(1970, 1, 1)).days * 86400 - SPEC["时区"] * 3600
    for i, (alt, a, b, segments, t) in enumerate(PERIODS):
        error, failure, daily, state = one((a, b), alt, job[0], cfg, segments)
        values[i] = summary(daily, error, failure, state[4])
        if t == observed and job[0] == 0 and job[2] == 3 and job[3] == 3 and job[5] == 0.06:
            example.extend([*job, alt, t + j * 86400, *r] for j, r in enumerate(daily) if r[1] > 0)
        if values[i, -1]:
            retained.append((i, daily))
    done = (values[:, 0] == 0) & (values[:, 10] > 0)
    counts = [int((values[:, 0] == status).sum()) for status in range(4)]
    traded = int(done.sum())
    metrics = [None] * 9
    if traded:
        ix = np.flatnonzero(done)
        v = values[ix]
        found = int(ix[np.lexsort((-v[:, 5], v[:, 9], -v[:, 6], -v[:, 2], -v[:, 3]))[0]])
        metrics = [
            v[:, 3].max(),
            v[:, 2].max(),
            v[:, 5].max(),
            v[:, 6].max(),
            v[:, 9].min(),
            float(np.median(v[:, 5])),
            float((v[:, 5] > 0).mean()),
            PERIODS[found][4],
            PERIODS[found][0],
        ]
    return [*job, *counts, traded, int(values[:, -1].sum()), *metrics], values, example, retained


def main(workers):
    started = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()), "输入变化"
    )
    meta = {"plan": KEY, "script": digest(Path(__file__))}
    dest = OUTPUT / "proof.json"
    if dest.exists():
        data = read(dest)
        require(all(data[k] == v for k, v in meta.items()), "版本变化")
        require(all(digest(OUTPUT / k) == v for k, v in data["files"].items()), "归档变化")
        print("已核对", OUTPUT)
        return
    for v in tab(PRIOR / "months.csv").itertuples():
        if v.月份 == "2026-03" and v.名单 == 0:
            STARTS[v.策略, v.环境, v.逐仓倍数, v.资金规则, v.维护率, v.止损比例, v.名单, v.月份] = v
    setup()
    enumerate_periods()
    jobs = combinations()
    require(len(STARTS) == len(jobs), "缺少复算对照")
    verify_original(jobs[0], parameters(*jobs[0][1:]))
    print("30日连续检验", len(jobs), len(PERIODS), time.monotonic() - started, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        all_runs = list(pool.map(batch, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    fields = ["策略", "环境", "逐仓倍数", "资金规则", "维护率", "止损比例"]
    header = fields + [
        "完整",
        "强平",
        "缺价",
        "未平",
        "有交易",
        "通过",
        "最长",
        "最多达标",
        "最高收益",
        "最高日下限",
        "最小总缺口",
        "收益中位数",
        "正收益比例",
        "最佳起点",
        "最佳名单",
    ]
    require(all(len(r[0]) == len(header) for r in all_runs), "汇总列数不符")
    write_csv(OUTPUT / "profiles.csv", header, [r[0] for r in all_runs])
    names = read(PRIOR / "proof.json")["fields"]
    write_csv(
        OUTPUT / "restart.csv", fields + ["名单", "日初"] + names, [r for group in all_runs for r in group[2]]
    )
    retained = {f"job{i}_window{j}": v for i, group in enumerate(all_runs) for j, v in group[3]}
    np.savez_compressed(
        OUTPUT / "windows.npz",
        grid=np.stack([r[1] for r in all_runs]),
        starts=np.array([[v[-1], v[0]] for v in PERIODS]),
        jobs=np.asarray(jobs),
        **retained,
    )
    files = {f: digest(OUTPUT / f) for f in ("profiles.csv", "restart.csv", "windows.npz")}
    frozen(
        dest,
        {
            **meta,
            "files": files,
            "fields": COLS,
            "passed": len(retained),
            "jobs": len(jobs),
            "periods": len(PERIODS),
            "elapsed": time.monotonic() - started,
        },
    )
    print("窗口核验", len(retained), time.monotonic() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
