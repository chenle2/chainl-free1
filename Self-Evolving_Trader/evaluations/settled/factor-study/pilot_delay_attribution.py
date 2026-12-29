from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import (
    DATA,
    MEASURES,
    YEARS,
    configure,
    execute,
    portion,
    settings,
    simulate,
    summarize,
)
from pilot_minimum_orders import matched
from pilot_monthly_feedback import FORECAST, prepare, publish
from pilot_monthly_feedback import OUTPUT as PRIOR
from pressure_audit import HOME, tab

from sim.delayed_entry import age_of_target, breaches, decompose, pause_rate, suppress
from sim.feedback import require
from sim.group_ledger import read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "delay-attribution-143"
PLAN = OUTPUT.with_suffix(".json")
KEY = "990ed10abbb0f0fcd9136a82c34e61649c9d151bf2c0b25508ad130bff44230d"
SPEC = read(PLAN)["design"]
EXPECTED = {}


def losses(current, cfg, alt, keys, job, mode, limit):
    nav = np.concatenate([current[k].minute for k in keys])
    balances = np.cumsum([len(current[k].minute) for k in keys])
    start = int(DATA[keys[0]].clock[0])
    flags, maximum = breaches(nav, start, SPEC["资金"], limit)
    expected = max(current[k].stats[0] for k in keys)
    require(abs(maximum - expected) < 1e-6, f"日内最大损失差异 {maximum} {expected}")
    header = [*job, mode, alt]
    episodes = []
    details = []
    logs = {k: (portion(k, 0, 12), current[k].trades[current[k].trades[:, 2] != 0]) for k in keys}
    for first, hit, worst, value, before, now, peak in flags:
        y = int(np.searchsorted(balances, hit, side="right"))
        key = keys[y]
        minute = hit - (int(balances[y - 1]) if y else 0)
        t = start + hit * 60
        args, exits = logs[key]
        parts = decompose(minute, args, exits, cfg)
        delta = sum(v[-2] for v in parts)
        checked = bool(np.isfinite(before) and np.isfinite(delta))
        if checked:
            require(abs(delta - before + now) < 1e-6, f"分钟归因差异 {t} {delta} {before} {now}")
        episodes.append(
            [
                *header,
                start + first * 60,
                t,
                start + worst * 60,
                value,
                before,
                now,
                peak,
                now - before,
                peak - now,
                len(parts),
                int(checked),
            ]
        )
        for j, *data in parts:
            details.append([*header, t, DATA[key].symbols[minute // 60, j], *data])
    return episodes, details


def controls(features):
    data = {}
    previous = {}
    for key in YEARS[1:]:
        y = key[0]
        target = features[key][1]
        view = DATA[key]
        scores = FORECAST[key, SPEC["训练期"], "原"]
        age = age_of_target(target, view.spans)
        lag = 0.0 if y == 2023 else previous[y - 1, 0]
        rates, previous[key] = pause_rate(target, scores, view.spans, lag)
        data[key] = age, scores, rates
    return data


def adjusted(job, cfg, ref, features, snapshots, mode):
    current = {(2022, 0): ref[2022, 0]}
    for key in YEARS[1:]:
        year = key[0]
        state = (SPEC["资金"], -1, SPEC["资金"], False) if year == 2023 else current[year - 1, 0].end
        args = portion(key, 0, 12)
        mask = suppress(*snapshots[key], args[0], mode, SPEC["延迟"][mode], SPEC["种子"])
        proposed = features[key][1] != 0
        count = int((mask & proposed & (features[key][0].direction == 0)).sum())
        season = execute(key, job, state, args, cfg, (~mask).astype(float), count)
        prior = ref[key].orders
        season.stats = np.r_[
            season.stats,
            ((season.orders != 0) & (prior == 0)).sum(),
            ((season.orders == 0) & (prior != 0)).sum(),
            (abs(season.orders - prior) > 1e-7).sum(),
        ]
        current[key] = season
    return current


def batch(job):
    _, delay, stress, wait = job
    cfg = settings((2, 24, delay, stress, wait))
    cfg[3] = 7.5 if stress else MEASURES["commission"]
    cfg[4] = MEASURES["increment"] + (8.0 if stress else 0.0)
    features = {}
    ref = simulate(job, cfg, 0, 0, {}, features)
    snapshots = controls(features)
    rows, assets, daily, pairs, episodes, orders = [], [], [], [], [], []
    for mode in range(len(SPEC["规则"])):
        current = adjusted(job, cfg, ref, features, snapshots, mode) if mode else ref
        if mode in (1, 2):
            pairs.extend(r for r in matched(1430 + mode, job, ref, current) if r[5] != 2022)
        for alt in (0, 1):
            keys = ((2023, 0), (2024, 0), (2025, 0), (2026, alt))
            row, items, days = summarize(job, SPEC["延迟"][mode], mode, 2023, alt, current, ref)
            if mode == 1:
                np.testing.assert_allclose(
                    [row[9], row[11], row[12], row[13]], EXPECTED[(*job, alt)], atol=1e-6, rtol=0
                )
            annual = [float((current[k].pnl - ref[k].pnl).sum()) for k in keys]
            rows.append([*row, *annual])
            assets.extend(items)
            daily.append(days)
            report, fills = losses(current, cfg, alt, keys, job, mode, SPEC["日损"])
            episodes.extend(report)
            orders.extend(fills)
    return rows, assets, np.stack(daily), pairs, episodes, orders


def risk_tables(output, data):
    leading = "规模 入场 高费 退出 规则 名单 "
    files = {}
    for i, name, fields in [
        (4, "breaches.csv", "日初 首次 最差 期初 之前损失 首次损失 最大损失 当分变化 后续损失 明细数 核平"),
        (
            5,
            "marks.csv",
            "首次 币种 数量 开仓 价格 预计平仓 平仓 平仓价 类型 前价 标记 市场变动 执行差 退出成本变化 资金费 手续费 分钟净额 触发至退出净价差",
        ),
    ]:
        records = [row for d in data for row in d[i]]
        columns = (leading + fields).split()
        require(all(len(r) == len(columns) for r in records), "日内明细字段错误")
        write_csv(output / name, columns, records)
        files[name] = digest(output / name)
    return files


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "历史输入变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/delayed_entry.py"))}
    target = OUTPUT / "proof.json"
    if target.exists():
        proof = read(target)
        require(all(proof[k] == v for k, v in meta.items()), "归档代码变化")
        require(
            all(digest(OUTPUT / k) == h for k, h in (proof["files"] | proof["risk"]).items()), "归档内容变化"
        )
        print("已验证归档", OUTPUT)
        return
    for row in tab(PRIOR / "profiles.csv").itertuples():
        if row.规则 == 4 and row.窗口 == SPEC["训练期"]:
            EXPECTED[row.规模, row.入场, row.高费, row.退出, row.名单] = (
                row.净收益,
                row.回撤,
                row.日损,
                row.开仓,
            )
    configure()
    prepare()
    jobs = [(float(s), *env) for s in SPEC["规模"] for env in SPEC["环境"]]
    print("原预测核对", len(jobs), time.monotonic() - start, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    risk = risk_tables(OUTPUT, data)
    publish(OUTPUT, data, {**meta, "risk": risk, "elapsed": time.monotonic() - start}, "等待")
    print("日内风险复核", time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
