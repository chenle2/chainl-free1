from __future__ import annotations

import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pressure_audit import HOME

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.paired_resampling import bounds
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "joint-feedback-150"
PLAN = OUTPUT.with_suffix(".json")
KEY = "824a433e61f0b87b5e5f2a64a9d68b53d23331bad4e468776cca1839ef311287"
SPEC = read(PLAN)["design"]
LENGTHS = SPEC["每年天数"]
RAW = None
CHECKS = {}
SOURCES = {}


def reference(k, values):
    require(len(values) == sum(LENGTHS) and np.isfinite(values).all(), "四年覆盖不完整")
    if k in CHECKS:
        np.testing.assert_allclose(values, CHECKS[k], atol=1e-6, rtol=0)
    CHECKS[k] = values


def trials(study, root):
    proof = read(root / "proof.json")
    require(digest(root.with_suffix(".json")) == proof["plan"], "计划摘要变化")
    require(all(digest(root / k) == v for k, v in proof["files"].items()), "账本摘要变化")
    if study == 146:
        with np.load(root / "daily.npz", allow_pickle=False) as a:
            for job, raw in zip(a["jobs"], a["pnl"], strict=True):
                for alt, (baseline, actual) in enumerate(raw):
                    key = (*job, alt)
                    reference(key, baseline)
                    yield (study, *key, 0, 2, 0), actual - baseline
        return
    with (root / "profiles.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with np.load(root / "daily.npz", allow_pickle=False) as a:
        raw = a["profits"] if study == 137 else a["pnl"]
    if study == 137:
        rows = [r for r in rows if r["开始年"] == "2023"]
    for r, values in zip(rows, raw, strict=True):
        if r["开始年"] != "2023":
            continue
        job = (float(r["规模"]), int(r["入场"]), int(r["高费"]), int(r["退出"]), int(r["名单"]))
        rule = int(r.get("规则", r.get("动作")))
        var = float(next(r[k] for k in ("窗口", "阈值", "盈幅", "时长", "覆盖", "开始时", "等待") if k in r))
        extra = int(r.get("递补机会", 0))
        require(abs(values.sum() - float(r["净收益"])) < 1e-6, "逐日净额差异")
        if not rule:
            reference(job, values)
            continue
        delta = values - CHECKS[job]
        require(abs(delta.sum() - float(r["增量"])) < 1e-6, "增量核对失败")
        if study == 149 and rule >= 3:
            SOURCES[(*job, var, rule)] = delta
        yield (study, *job, var, rule, extra), delta


def historical():
    rows = []
    start = 0
    for i, count in enumerate(LENGTHS):
        end = start + count
        if i:
            for size in sorted({k[0] for k in SOURCES}):
                combos = sorted({k[1:4] for k in SOURCES if k[0] == size})
                require(len(combos) == 8, "执行情形数量异常")
                methods = sorted({k[-2:] for k in SOURCES if k[0] == size})
                require(len(methods) == 18, "择时方法数量变化")
                estimates = [
                    min(SOURCES[(size, *execution, 0, n, r)][: start - 1].sum() for execution in combos)
                    for n, r in methods
                ]
                j = int(np.argmax(estimates))
                n, r = methods[j] if estimates[j] > 0 else (0, 0)
                for alt in range(1 + int(i == 3)):
                    for m, c, w in combos:
                        change = SOURCES[size, m, c, w, alt, n, r][start:end].sum() if r else 0.0
                        rows.append(
                            [
                                2023 + i,
                                size,
                                start - 1,
                                n,
                                r,
                                estimates[j],
                                m,
                                c,
                                w,
                                alt,
                                change,
                                change / (count * 24),
                            ]
                        )
        start = end
    return rows


def sample(job):
    tag, params, width, seed = job
    single, joint, critical = bounds(RAW, params, width, SPEC["抽样"], seed, SPEC["置信"])
    return tag + str(width), single, joint, critical


def main(workers):
    global RAW
    started = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "评估输入变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__))}
    summary = OUTPUT / "proof.json"
    if summary.exists():
        proof = read(summary)
        require(all(proof[k] == v for k, v in meta.items()), "版本变化")
        require(all(digest(OUTPUT / k) == v for k, v in proof["files"].items()), "输出变化")
        print("已核对", OUTPUT)
        return
    records = []
    paths = []
    unique = {}
    mapping = []
    for i, tag in SPEC["批次"].items():
        for k, delta in trials(int(i), HOME / tag):
            records.append(list(k))
            key = sha256(delta.tobytes()).digest()
            if key not in unique:
                unique[key] = len(paths)
                paths.append(delta)
            mapping.append(unique[key])
    require(len(set(map(tuple, records))) == len(records), "版本编号重复")
    RAW = np.stack(paths, axis=1)
    choices = historical()
    print("逐日对齐", len(records), len(paths), len(CHECKS), time.monotonic() - started, flush=True)
    jobs = [
        (name, period, width, SPEC["种子"] + width + block * 1000)
        for block, (name, period) in enumerate([("年内", LENGTHS), ("全段", [sum(LENGTHS)])])
        for width in SPEC["日块"]
    ]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        result = list(pool.map(sample, jobs))
    fields = ["研究", "规模", "入场", "高费", "退出", "名单", "参数", "规则", "递补"]
    fields += ["净增量", "每小时增量", "去五日", "去最佳月", "改善年数"]
    groups = np.array([(date(2023, 1, 1) + timedelta(days=i)).strftime("%Y-%m") for i in range(len(RAW))])
    largest_month = np.stack([RAW[groups == m].sum(0) for m in np.unique(groups)]).max(0)
    highest = np.maximum(np.partition(RAW, -5, axis=0)[-5:], 0).sum(0)
    years = np.stack([part.sum(0) for part in np.split(RAW, np.cumsum(LENGTHS)[:-1])])
    total = RAW.sum(0)
    columns = [
        total,
        total / (24 * len(RAW)),
        total - highest,
        total - np.maximum(0, largest_month),
        (years > 1e-8).sum(0),
    ]
    levels = {}
    for name, single, joint, critical in result:
        fields.extend([name + "单项下限", name + "联合下限"])
        columns.extend([single, joint])
        levels[name] = critical
    all_values = np.stack(columns, axis=1)[mapping]
    decisions = all_values[:, 6::2].min(axis=1) > 0
    data = [[*k, *v] for k, v in zip(records, all_values, strict=True)]
    output = [
        "年份",
        "规模",
        "训练天数",
        "窗口",
        "规则",
        "训练最差",
        "入场",
        "高费",
        "退出",
        "名单",
        "年度增量",
        "每小时增量",
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for label, header, body in [("bounds.csv", fields, data), ("annual.csv", output, choices)]:
        require(all(len(v) == len(header) for v in body), "输出字段不符")
        write_csv(OUTPUT / label, header, body)
        files[label] = digest(OUTPUT / label)
    frozen(
        summary,
        {
            **meta,
            "files": files,
            "joint": int(decisions.sum()),
            "tested": len(records),
            "paths": len(paths),
            "levels": levels,
            "elapsed": time.monotonic() - started,
        },
    )
    print("联合复核", int(decisions.sum()), len(records), time.monotonic() - started, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
