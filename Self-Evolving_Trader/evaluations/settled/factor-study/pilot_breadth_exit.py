from __future__ import annotations

import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from numba import njit
from pilot_capped_engine import priority
from pilot_peak_return import DEST as PREVIOUS
from pilot_peak_return import MEASURES, initialize
from pilot_sequence import BASE, DATA, QUEUE, portion, run, settings
from pilot_sequence_engine import eligibility
from pressure_audit import HOME, tab

from sim.breadth import breadth, decisions, holdings
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "breadth-exit-139"
PLAN = OUTPUT.with_suffix(".json")
KEY = "fc81261c566002b5bb58603275ea93c6192e9f4c855e02fe7b7cd6edeb74067e"
SPEC = read(PLAN)["design"]
YEARS = ((2022, 0), (2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1))
ORIGINAL = {}
CONTEXT = {}


@dataclass
class Season:
    end: tuple
    minute: np.ndarray
    pnl: np.ndarray
    orders: np.ndarray
    trades: np.ndarray
    stats: np.ndarray


@njit(cache=True)
def shortlist(spans, lot, hour, tape, marks, rank, risk, ordered, cfg):
    out = np.zeros_like(rank)
    stats = np.zeros(20)
    limits = np.zeros(20)
    t = int(cfg[2]) - 1
    drift = cfg[9] / 10000.0
    for m, (left, right) in enumerate(spans):
        for h in range(left, right):
            ref = tape[h, t, :, 0]
            ticks = hour[h, :, 4]
            allowed = (hour[h, :, 5] > 0) & ((rank[h] >= 0) | (risk[h] <= 0))
            eligibility(allowed, ref, marks[h, t, :, 3], rank[h], ticks, lot[m], cfg[1], drift, stats)
            priority(
                rank[h],
                allowed,
                lot[m],
                ref,
                ticks,
                cfg[10],
                out[h],
                limits,
                stats,
                ordered[m],
                cfg[1],
                drift,
            )
    return out


def configure():
    plan = read(PLAN)
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in plan["inputs"].items()), "前序输入变化"
    )
    initialize()
    for row in tab(PREVIOUS / "profiles.csv").itertuples():
        if not row.动作:
            ORIGINAL[row.规模, row.入场, row.高费, row.退出, row.开始年, row.名单] = (
                row.净收益,
                row.回撤,
                row.日损,
                row.开仓,
                row.手续费,
                row.资金费,
                row.止损,
            )
    for key in YEARS:
        args = portion(key, 0, 12)
        tape = args[4]
        flow = tape[:, :, :, 3:5].sum(axis=1)
        for n in SPEC["窗口"]:
            CONTEXT[key, n] = breadth(tape[:, -1, :, 0], flow, args[1], n, SPEC["比例"], SPEC["最少"])
    print("历史基准", len(ORIGINAL), "市场窗口", len(CONTEXT), flush=True)


def execute(key, job, state, args, cfg, scale, changes):
    level = np.zeros(20)
    level[0] = 100.0
    level[10:15] = BASE["缓冲"]
    checks = np.zeros(15)
    result = run(
        *args, cfg, *state, True, 1.0, job[0], level, True, 2, 1, checks, QUEUE[key][1], 1, False, scale
    )
    error, stamp, equity, pnl, info, nav, counts, trades = result
    require(
        not error and not checks[8] and not level[18] and np.nanmin(nav) > 0,
        f"回放错误 {key} {job} {error} {stamp}",
    )
    require(abs(state[0] + pnl.sum() - equity) < 1e-6 and abs(equity - info[-1, 13]) < 1e-6, "期末余额差异")
    np.testing.assert_allclose(pnl.sum(axis=1), info[:, 1] - info[:, 0], atol=1e-6, rtol=0)
    orders = np.zeros_like(pnl)
    opening = trades[trades[:, 2] == 0.0]
    hour = ((opening[:, 0] - args[0][0]) // 3600).astype(int)
    orders[hour, opening[:, 1].astype(int)] = opening[:, 3] * opening[:, 4]
    require(
        not orders[scale == 0].any() and abs(abs(orders).sum() - info[:, 4].sum()) < 1e-6, "开仓金额不一致"
    )
    require(abs(trades[:, 5].sum() - info[:, 2].sum()) < 1e-6, "手续费不一致")
    stats = np.array(
        [
            info[:, 9].max(),
            info[:, 7].sum(),
            info[:, 2].sum(),
            info[:, 3].sum(),
            counts[10],
            info[:, 4].sum(),
            info[:, 5].sum(),
            changes,
            counts[6],
            counts[15],
        ]
    )
    end = equity, int(info[-1, 14]), info[-1, 15], bool(info[-1, 10])
    return Season(end, nav, pnl, orders, trades, stats)


def simulate(job, cfg, mode, length, reference, features):
    series = {}
    for key in YEARS:
        year = key[0]
        state = (SPEC["资金"], -1, SPEC["资金"], False) if year <= 2023 else series[year - 1, 0].end
        args = list(portion(key, 0, 12))
        rank = args[6]
        scale = np.ones_like(rank)
        changed = 0
        if mode:
            held, preferred = features[key]
            mask = decisions(CONTEXT[key, length], held, mode)
            if mode == 5:
                scale[mask & (rank < 0)] = 0.0
                changed = int((mask & (preferred < 0)).sum())
            else:
                omitted = mask & (rank * held.direction > 0)
                changed = int((mask & (preferred * held.direction > 0)).sum())
                if mode == 6:
                    omitted |= omitted.any(axis=1, keepdims=True) & (preferred == 0)
                args[6] = np.where(omitted, 0.0, rank)
        result = execute(key, job, state, args, cfg, scale, changed)
        if not mode:
            delay = job[1]
            held = holdings(args[0] + delay * 60, args[5][:, delay - 1, :, 3], result.trades)
            chosen = shortlist(*args[1:8], args[9], cfg)
            require(not result.orders[chosen == 0].any(), "优先顺序与成交日志不一致")
            features[key] = held, chosen
        else:
            result.stats = np.r_[
                result.stats,
                ((result.orders != 0) & (reference[key].orders == 0)).sum(),
                ((result.orders == 0) & (reference[key].orders != 0)).sum(),
                (abs(result.orders - reference[key].orders) > 1e-7).sum(),
            ]
        series[key] = result
    return series


def summarize(job, length, mode, start, alt, actual, ref):
    keys = [(2022, 0)] if start == 2022 else [(2023, 0), (2024, 0), (2025, 0), (2026, alt)]
    prefix = [*job, length, mode, start, alt]
    diff = Counter()
    for k in keys:
        changes = actual[k].pnl - ref[k].pnl
        for left, right in DATA[k].spans:
            diff.update(dict(zip(DATA[k].symbols[left], changes[left:right].sum(axis=0), strict=True)))
    values = [actual[k] for k in keys]
    curve = np.concatenate([[SPEC["资金"]]] + [v.minute for v in values])
    dd = 100 * np.nanmax(1 - curve / np.fmax.accumulate(curve))
    hours = np.concatenate([v.pnl.sum(1) for v in values])
    prior = np.concatenate([ref[k].pnl.sum(1) for k in keys])
    days = hours.reshape(-1, 24).sum(1)
    delta = (hours - prior).reshape(-1, 24).sum(1)
    require(
        len(hours) * 60 + 1 == len(curve) and abs(hours.sum() + SPEC["资金"] - curve[-1]) < 1e-6,
        "小时金额差异",
    )
    require(abs(sum(diff.values()) - delta.sum()) < 1e-6, "按币种核算差异")
    totals = np.sum([v.stats for v in values], axis=0)
    totals[0] = max(v.stats[0] for v in values)
    baseline = ORIGINAL[(*job, start, alt)]
    if not mode:
        np.testing.assert_allclose([hours.sum(), dd, *totals[:5]], baseline, rtol=0, atol=1e-6)
        totals = np.r_[totals, 0, 0, 0]
    best = max(diff, key=diff.get)
    row = [
        *prefix,
        len(hours),
        hours.sum(),
        hours.mean(),
        dd,
        *totals,
        days.min(),
        delta.sum(),
        delta.mean() / 24,
        dd - baseline[1],
        delta.sum() - np.maximum(np.sort(delta)[-5:], 0).sum(),
        delta.sum() - max(0, diff[best]),
        best,
        int(np.sum(delta > 1e-7)),
        int(np.sum(delta < -1e-7)),
    ]
    return row, [[*prefix, name, v] for name, v in diff.items() if abs(v) > 1e-9], days


def batch(job):
    _, delay, high, wait = job
    cfg = settings((2, 24, delay, high, wait))
    cfg[3] = 7.5 if high else MEASURES["commission"]
    cfg[4] = MEASURES["increment"] + (8.0 if high else 0)
    features = {}
    ref = simulate(job, cfg, 0, 0, {}, features)
    variants = [(0, 0)] + [(n, i) for n in SPEC["窗口"] for i in range(1, len(SPEC["规则"]))]
    rows, attribution, daily = [], [], []
    for length, mode in variants:
        actual = simulate(job, cfg, mode, length, ref, features) if mode else ref
        for start, alt in ((2022, 0), (2023, 0), (2023, 1)):
            row, items, days = summarize(job, length, mode, start, alt, actual, ref)
            rows.append(row)
            attribution.extend(items)
            daily.append(np.pad(days, (0, 1454 - len(days)), constant_values=np.nan))
    return rows, attribution, np.stack(daily)


def main(workers):
    if (OUTPUT / "proof.json").exists():
        proof = read(OUTPUT / "proof.json")
        require(proof["plan"] == KEY and proof["script"] == digest(Path(__file__)), "已归档的版本不一致")
        require(proof["factors"] == digest(Path("sim/breadth.py")), "因子版本不一致")
        require(all(digest(OUTPUT / f) == v for f, v in proof["files"].items()), "归档摘要变化")
        print("已验证归档", OUTPUT)
        return
    t = time.monotonic()
    configure()
    jobs = [(float(s), *env) for s in SPEC["规模"] for env in SPEC["环境"]]
    args = portion((2023, 0), 0, 12)
    shortlist(*args[1:8], args[9], settings((2, 24, 15, 0, 1)))
    print("并行回放", len(jobs), "耗时", time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fields = "规模 入场 高费 退出 窗口 规则 开始年 名单 "
    result = "小时 净收益 每小时 回撤 日损 开仓 手续费 资金费 止损 开仓额 平仓额 干预目标 缺价 移除 递补 取消 改单 最差日 增量 每小时增量 回撤增量 去五日 去一币 最大贡献币 改善日 恶化日"
    files = {}
    for i, name, fields2 in [(0, "profiles", result), (1, "assets", "币种 增量")]:
        path = OUTPUT / (name + ".csv")
        rows = [row for d in data for row in d[i]]
        columns = (fields + fields2).split()
        require(all(len(r) == len(columns) for r in rows), "列数不一致")
        write_csv(path, columns, rows)
        files[path.name] = digest(path)
    daily = OUTPUT / "daily.npz"
    np.savez_compressed(daily, pnl=np.concatenate([d[2] for d in data]))
    files[daily.name] = digest(daily)
    frozen(
        OUTPUT / "proof.json",
        {
            "plan": KEY,
            "script": digest(Path(__file__)),
            "factors": digest(Path("sim/breadth.py")),
            "files": files,
            "fees": MEASURES["commission"],
            "extra": MEASURES["increment"],
            "elapsed": time.monotonic() - t,
        },
    )
    print("压力复核", len(jobs), time.monotonic() - t, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
