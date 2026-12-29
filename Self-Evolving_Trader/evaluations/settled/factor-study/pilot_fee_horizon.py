from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_adverse_budget import models, replay
from pilot_allocation_feedback import fit
from pilot_breadth_exit import DATA, YEARS, execute, portion
from pilot_carry_window import checks
from pilot_delay_attribution import losses
from pilot_minimum_orders import matched
from pilot_stop_exposure import compare
from pilot_switch_stability import OUTPUT as PRIOR
from pilot_time_coverage import prepare_all, simulation
from pressure_audit import HOME, tab

from sim.early_cost import observe
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "fee-horizon-155"
PLAN = OUTPUT.with_suffix(".json")
KEY = "f11154851acb75b3d930cf0ae2546d8a6fc145dc7bfbd0334752a840fc9b204a"
SPEC = read(PLAN)["design"]
CONTROL = {}


def trial(job, cfg, features, signals, alerts, mode):
    current = {}
    for key in YEARS[1:]:
        year = key[0]
        state = (SPEC["资金"], -1, SPEC["资金"], False) if year == 2023 else current[year - 1, 0].end
        args = list(portion(key, 0, 12))
        original, factor = signals[key, 5 if job[0] == 1 else 6]
        excluded = alerts[key].active[mode - 1] * original > 0
        admitted = features[key][1] != 0
        changed = int((excluded & admitted).sum())
        blocked = excluded | (excluded.any(axis=1, keepdims=True) & ~admitted)
        args[6] = np.where(blocked, 0.0, original)
        current[key] = execute(key, job, state, args, cfg, factor, changed)
        require(not current[key].orders[blocked].any(), "退出后错误重入")
    return current


def totals(job, length, mode, current, ref, alerts, cfg, alt):
    keys = ((2023, 0), (2024, 0), (2025, 0), (2026, alt))
    series = [current[k] for k in keys]
    curve = np.concatenate([[SPEC["资金"]], *[v.minute for v in series]])
    dd = 100 * np.nanmax(1 - curve / np.fmax.accumulate(curve))
    path = np.concatenate([v.pnl.sum(1) for v in series]).reshape(-1, 24).sum(1)
    require(abs(path.sum() + SPEC["资金"] - curve[-1]) < 1e-6 and len(path) == 1454, "净值未核平")
    stats = np.stack([d.stats[:10] for d in series])
    if not mode:
        np.testing.assert_allclose(
            [path.sum(), dd, stats[:, 0].max(), *stats[:, 1:4].sum(0)],
            CONTROL[(*job, alt)],
            atol=1e-6,
            rtol=0,
        )
    eligible = (
        sum(int(alarms.first[mode - 1].any(axis=1).sum()) for k, alarms in alerts.items() if k in keys)
        if mode
        else 0
    )
    changed = sum(int((np.abs(ref[k].orders - current[k].orders) > 1e-7).sum()) for k in keys)
    increase = compare(keys, current, ref)
    episodes, _ = losses(current, cfg, alt, keys, job, mode, SPEC["日损"])
    return [
        *job,
        length,
        mode,
        alt,
        path.sum(),
        path.mean() / 24,
        dd,
        stats[:, 0].max(),
        *stats[:, 1:5].sum(0),
        eligible,
        stats[:, 7].sum() if mode else 0,
        changed,
        path.min(),
        len(episodes),
        *increase,
    ], path


def batch(job):
    cfg, raw, features = simulation(job)
    signals = models(job, features)
    ref, _ = replay(job, cfg, raw, features, signals, 1 if job[0] == 1 else 2)
    profiles, days, pairs, observations = [], [], [], []
    for alt in (0, 1):
        row, path = totals(job, 0, 0, ref, ref, {}, cfg, alt)
        profiles.append(row)
        days.append(path)
    for length in SPEC["窗口"]:
        alerts = {}
        for key in YEARS[1:]:
            args = portion(key, 0, 12)
            view = DATA[key]
            alerts[key] = observe(args[0], ref[key].trades, args[5], args[3], cfg, length)
            if length == SPEC["主窗口"]:
                for h, j, *metrics in alerts[key].values:
                    observations.append(
                        [
                            *job,
                            *key,
                            int(view.clock[int(h)]) + job[1] * 60,
                            view.symbols[int(h), int(j)],
                            *metrics,
                        ]
                    )
        for mode in range(1, len(SPEC["规则"])):
            current = trial(job, cfg, features, signals, alerts, mode)
            if length == SPEC["主窗口"] and mode == SPEC["主规则"]:
                group = {(2022, 0): raw[2022, 0]}
                pairs.extend(r for r in matched(155, job, group | ref, group | current) if r[5] != 2022)
            for alt in (0, 1):
                row, path = totals(job, length, mode, current, ref, alerts, cfg, alt)
                profiles.append(row)
                days.append(path)
    return profiles, np.stack(days), pairs, observations


def main(workers):
    started = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "原始输入变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "signals": digest(Path("sim/early_cost.py"))}
    output = OUTPUT / "proof.json"
    if output.exists():
        cert = read(output)
        require(all(cert[k] == v for k, v in meta.items()), "程序摘要变化")
        require(all(digest(OUTPUT / f) == v for f, v in cert["files"].items()), "输出变化")
        print("已验证", OUTPUT)
        return
    for row in tab(PRIOR / "profiles.csv").itertuples():
        if (row.规模, row.规则) in ((1, 3), (2, 8)):
            CONTROL[row.规模, row.入场, row.高费, row.退出, row.名单] = (
                row.净收益,
                row.回撤,
                row.日损,
                row.开仓,
                row.手续费,
                row.资金费,
            )
    require(len(CONTROL) == 32, "对照数量不符")
    prepare_all()
    checks()
    fit()
    jobs = [(float(s), t, *env) for s in SPEC["规模"] for t in SPEC["时点"] for env in SPEC["费用"]]
    print("多时点评价", len(jobs), time.monotonic() - started, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        results = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fields = "规模 入场 高费 退出 分钟 规则 名单 净收益 每小时 回撤 日损 开仓 手续费 资金费 止损 触发时点 干预小时合约 改单 最差日 触线日 增量 每小时增量 去五日 去一币"
    sample = "规模 入场 高费 退出 年 名单 时刻 币种 数量 同批数 完整 毛收益 净收益 一小时 同批毛额 同批净额 同批一小时"
    files = {}
    for index, name, columns in [
        (0, "profiles.csv", fields.split()),
        (2, "positions.csv", list(tab(PRIOR / "positions.csv").columns)),
        (3, "observed.csv", sample.split() + SPEC["规则"][1:]),
    ]:
        rows = [v for r in results for v in r[index]]
        require(all(len(r) == len(columns) for r in rows), "报表字段数不同")
        write_csv(OUTPUT / name, columns, rows)
        files[name] = digest(OUTPUT / name)
    np.savez_compressed(OUTPUT / "daily.npz", pnl=np.concatenate([r[1] for r in results]))
    files["daily.npz"] = digest(OUTPUT / "daily.npz")
    frozen(output, {**meta, "files": files, "elapsed": time.monotonic() - started})
    print("成本触发复核", time.monotonic() - started, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
