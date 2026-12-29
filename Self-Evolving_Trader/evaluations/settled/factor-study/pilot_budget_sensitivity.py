from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_allocation_feedback import fit
from pilot_breadth_exit import YEARS
from pilot_carry_window import checks
from pilot_delay_attribution import losses
from pilot_minimum_orders import matched
from pilot_stop_exposure import OUTPUT as PRIOR
from pilot_stop_exposure import compare, make_schedules, replay
from pilot_time_coverage import prepare_all, simulation
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "budget-sensitivity-154"
PLAN = OUTPUT.with_suffix(".json")
KEY = "5c7bd0f8c8652c85e5496f73e1e1724e25fed24e55aab1e183aa521672be66a3"
SPEC = read(PLAN)["design"]
KNOWN = {}


def amounts(data, keys, limit):
    levels = np.concatenate([[SPEC["资金"]], *[data[k].minute for k in keys]])
    profit = np.concatenate([data[k].pnl.sum(1).reshape(-1, 24).sum(1) for k in keys])
    require(
        len(levels) == 34896 * 60 + 1 and abs(profit.sum() + SPEC["资金"] - levels[-1]) < 1e-6, "净额不一致"
    )
    dd = 100 * np.nanmax(1 - levels / np.fmax.accumulate(levels))
    metrics = np.stack([data[k].stats for k in keys])
    require(metrics[:, 3].max() <= limit + 1e-6, "预算被突破")
    return profit, [
        profit.sum(),
        profit.mean() / 24,
        dd,
        *metrics[:, :4].max(0),
        *metrics[:, 4:].sum(0),
        profit.min(),
    ]


def batch(job):
    size, delay, stress, wait = job
    cfg, initial, features = simulation((2.0, delay, stress, wait))
    prepared = make_schedules(features)
    base = replay(2.0, cfg, prepared, 2)
    references = {}
    for alt in (0, 1):
        keys = (*YEARS[1:4], (2026, alt))
        _, values = amounts(base, keys, 0.8)
        np.testing.assert_allclose(values, KNOWN[2.0, delay, stress, wait, 0.06, alt], atol=1e-6, rtol=0)
        references[alt] = values
    rows, days, alerts, orders, pairs = [], [], [], [], []
    for limit in SPEC["预算"]:
        cfg[7] = limit
        for cut in SPEC["距离"]:
            cfg[5] = cut
            raw = replay(size, cfg, prepared, 0)
            new = replay(size, cfg, prepared, 2)
            if [size, cut, limit] == SPEC["主组"]:
                before = {(2022, 0): initial[2022, 0], **base}
                after = {(2022, 0): initial[2022, 0], **new}
                pairs.extend(r for r in matched(154, job, before, after) if r[5] != 2022)
            for alt in (0, 1):
                keys = (*YEARS[1:4], (2026, alt))
                path, metrics = amounts(new, keys, limit)
                old, original = amounts(raw, keys, limit)
                if limit == 0.8 and cut == 0.05:
                    np.testing.assert_allclose(metrics, KNOWN[(*job, cut, alt)], atol=1e-6, rtol=0)
                direct = compare(keys, new, base)
                equal = compare(keys, new, raw)
                require(abs(metrics[0] - original[0] - equal[0]) < 1e-6, "同组比较不符")
                rows.append(
                    [
                        *job,
                        cut,
                        limit,
                        alt,
                        *metrics,
                        *direct,
                        *equal,
                        metrics[2] - references[alt][2],
                        metrics[3] - references[alt][3],
                        metrics[2] - original[2],
                        metrics[3] - original[3],
                    ]
                )
                days.append(np.stack([old, path]))
                breaches, marks = losses(new, cfg, alt, keys, job, 2, limit)
                alerts.extend([v[:4] + [cut, limit] + v[4:] for v in breaches])
                orders.extend([v[:4] + [cut, limit] + v[4:] for v in marks])
    return rows, days, alerts, orders, pairs


def fields():
    return [
        "净收益",
        "每小时",
        "回撤",
        "日损",
        "最大开仓",
        "最大持仓",
        "风险估计",
        "开仓",
        "止损",
        "手续费",
        "资金费",
        "开仓额",
        "缺价",
        "锁定",
        "持仓分钟",
        "最差日",
    ]


def main(workers):
    started = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "输入摘要变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__))}
    target = OUTPUT / "proof.json"
    if target.exists():
        proof = read(target)
        require(all(proof[k] == v for k, v in meta.items()), "版本变化")
        require(all(digest(OUTPUT / f) == h for f, h in proof["files"].items()), "原始数据变化")
        print("已复核", OUTPUT)
        return
    for row in tab(PRIOR / "profiles.csv").itertuples():
        if row.策略 == 2 and row.止损距离 in (0.05, 0.06):
            KNOWN[row.规模, row.入场, row.高费, row.退出, row.止损距离, row.名单] = [
                getattr(row, k) for k in fields()
            ]
    prepare_all()
    checks()
    fit()
    jobs = [(float(s), tick, *env) for s in SPEC["规模"] for tick in SPEC["时点"] for env in SPEC["费用"]]
    print("预算敏感性", len(jobs), time.monotonic() - started, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    headers = ["规模", "入场", "高费", "退出", "止损距离", "预算", "名单"] + fields()
    headers.extend(
        [p + v for p in ("相对参考", "相对同组") for v in ("净增量", "每小时", "去五日", "去一币")]
    )
    headers.extend(["参考回撤变化", "参考日损变化", "同组回撤变化", "同组日损变化"])
    files = {}
    for i, file in [(0, "profiles.csv"), (2, "breaches.csv"), (3, "marks.csv"), (4, "positions.csv")]:
        if i == 0:
            columns = headers
        else:
            columns = list(tab(PRIOR / file).columns)
            if i != 4:
                columns.insert(5, "预算")
        rows = [row for job in data for row in job[i]]
        require(all(len(v) == len(columns) for v in rows), "报表字段差异")
        write_csv(OUTPUT / file, columns, rows)
        files[file] = digest(OUTPUT / file)
    np.savez_compressed(OUTPUT / "daily.npz", pnl=np.concatenate([np.stack(block[1]) for block in data]))
    files["daily.npz"] = digest(OUTPUT / "daily.npz")
    frozen(target, {**meta, "files": files, "elapsed": time.monotonic() - started})
    print("完成预算对照", len(jobs), time.monotonic() - started, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
