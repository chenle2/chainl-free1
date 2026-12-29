from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_allocation_feedback import fit
from pilot_breadth_exit import (
    MEASURES,
    QUEUE,
    YEARS,
    execute,
    portion,
    settings,
    shortlist,
)
from pilot_budget_sensitivity import amounts, fields
from pilot_carry_window import checks
from pilot_holding_band import OUTPUT as PREVIOUS
from pilot_holding_band import candidates, held
from pilot_minimum_orders import matched
from pilot_stop_exposure import compare, make_schedules, replay
from pilot_time_coverage import prepare_all
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.holding_band import keep, proposes, tenure
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "execution-holdout-157"
PLAN = OUTPUT.with_suffix(".json")
KEY = "4299022b39cfb7d1b80d7af2acbd0ebe68e80778a91504d1d6ccfb19184aa56d"
SPEC = read(PLAN)["design"]
KNOWN = {}
FIRST = (2022, 0)


def desired(key, cfg):
    args = portion(key, 0, 12)
    return shortlist(*args[1:8], args[9], cfg)


def initial(cfg, size, selected):
    args = list(portion(FIRST, 0, 12))
    state = (SPEC["资金"], -1, SPEC["资金"], False)
    rank = args[6]
    scale = np.ones_like(rank)
    reference = execute(FIRST, [size], state, args, cfg, scale, 0)
    check = proposes(rank, selected, args[2][:, 2], args[1], SPEC["门槛"], cfg[1] * 0.98)
    args[6] = check
    verified = shortlist(*args[1:8], args[9], cfg)
    retained = np.where(verified != 0, check, 0.0)
    durations = tenure(selected, retained, args[1])
    groups = {0: reference}
    for n in SPEC["等待"]:
        args[6], factor, only = keep(rank, scale, selected, retained, durations, n, QUEUE[FIRST][1])
        result = execute(FIRST, [size], state, args, cfg, factor, int(only.sum()))
        require(not result.orders[only].any(), "2022年已暂停的新仓仍然成交")
        groups[n] = result
    return groups


def historical(job, groups):
    reference = groups[0]
    env, size, cut, arm, delay, wait, fee, slip, share = job
    records = []
    for horizon, season in groups.items():
        path = season.pnl.sum(1).reshape(-1, 24).sum(1)
        curve = np.r_[SPEC["资金"], season.minute]
        draw = 100 * np.nanmax(1 - curve / np.fmax.accumulate(curve))
        diff = compare([FIRST], {FIRST: season}, {FIRST: reference})
        hours = len(season.pnl)
        require(hours == len(reference.pnl) == 365 * 24, "2022年时间范围不一致")
        diff[1] = diff[0] / hours
        require(abs(path.mean() / 24 - reference.pnl.sum(1).mean() - diff[1]) < 1e-10, "2022年时均差异")
        records.append(
            [
                env,
                size,
                cut,
                arm,
                delay,
                wait,
                fee,
                slip,
                share,
                horizon,
                path.sum(),
                path.mean() / 24,
                draw,
                *season.stats[:5],
                *diff,
            ]
        )
    return records


def batch(job):
    env, size, cut, arm, delay, wait, fee, extra, share = job
    cfg = settings((2, 24, delay, 0, wait))
    cfg[3] = fee
    cfg[4] = MEASURES["increment"] + extra
    cfg[5] = cut
    cfg[8] = share
    features = {k: (None, desired(k, cfg)) for k in YEARS}
    earlier = initial(cfg, size, features[FIRST][1])
    year = historical(job, earlier)
    menu = make_schedules(features)
    base = replay(size, cfg, menu, arm)
    permitted = candidates(menu, arm, cfg, SPEC["门槛"])
    logs, days, pairs = [], [], []
    primary = next(r[3] for r in SPEC["账户"] if r[0] == size)
    for n in (0, *SPEC["等待"]):
        observations = 0
        if n:
            policy, flag = held(menu, arm, cfg, permitted, n)
            current = replay(size, cfg, policy, arm)
            require(all(not current[k].orders[flag[k]].any() for k in YEARS[1:]), "延续仓位产生新增交易")
        else:
            current = base
        if n == primary:
            warm = {FIRST: earlier[0]}
            pairs.extend(
                [env, *row]
                for row in matched(157, (size, delay, fee, wait), warm | base, warm | current)
                if row[5] != 2022
            )
        for alt in (0, 1):
            keys = ((2023, 0), (2024, 0), (2025, 0), (2026, alt))
            dates, metrics = amounts(current, keys, SPEC["日损"])
            if env < 8 and n in (0, 6, 12):
                np.testing.assert_allclose(
                    metrics, KNOWN[size, delay, env % 2, wait, n, alt], rtol=0, atol=1e-6
                )
            diff = compare(keys, current, base)
            require(abs(diff[1] * len(dates) * 24 - diff[0]) < 1e-7, "四年每小时增量核对失败")
            if n:
                observations = sum(int(flag[k].sum()) for k in keys)
            logs.append([*job, n, alt, *metrics, observations, *diff])
            days.append(dates)
    return logs, np.stack(days), year, pairs


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()), "输入变化"
    )
    meta = {"plan": KEY, "script": digest(Path(__file__))}
    output = OUTPUT / "proof.json"
    if output.exists():
        proof = read(output)
        require(all(proof[k] == v for k, v in meta.items()), "代码变化")
        require(all(digest(OUTPUT / f) == h for f, h in proof["files"].items()), "旧档案变化")
        print("已核对", OUTPUT)
        return
    for row in tab(PREVIOUS / "profiles.csv").itertuples():
        if not row.宽限 or row.门槛 == SPEC["门槛"]:
            KNOWN[row.规模, row.入场, row.高费, row.退出, row.宽限, row.名单] = [
                getattr(row, k) for k in fields()
            ]
    prepare_all()
    checks()
    fit()
    original = [
        (delay, wait, 7.5 if high else MEASURES["commission"], 8.0 if high else 0.0, 0.01)
        for delay in SPEC["时点"]
        for high, wait in SPEC["费用"]
    ]
    jobs = [
        (i, float(s), cut, arm, *env)
        for s, cut, arm, _ in SPEC["账户"]
        for i, env in enumerate([*original, *SPEC["额外环境"]])
    ]
    print("执行与2022年压力", len(jobs), time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        values = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    base = ["环境", "规模", "止损距离", "策略", "入场", "等待", "费率", "额外滑点", "参与率", "宽限"]
    change = ["增量", "每小时增量", "去五日", "去一币"]
    columns = base + ["名单"] + fields() + ["保留目标"] + change
    older = base + ["净收益", "每小时", "回撤", "日损", "开仓", "手续费", "资金费", "止损"] + change
    labels = list(tab(PREVIOUS / "positions.csv").columns)
    labels[3] = "费率"
    files = {}
    for index, file, header in [
        (0, "profiles.csv", columns),
        (2, "year2022.csv", older),
        (3, "positions.csv", ["环境", *labels]),
    ]:
        rows = [r for q in values for r in q[index]]
        require(all(len(r) == len(header) for r in rows), "字段数量变化")
        write_csv(OUTPUT / file, header, rows)
        files[file] = digest(OUTPUT / file)
    np.savez_compressed(OUTPUT / "daily.npz", pnl=np.concatenate([v[1] for v in values]))
    files["daily.npz"] = digest(OUTPUT / "daily.npz")
    frozen(output, {**meta, "files": files, "elapsed": time.monotonic() - t})
    print("对照核验完成", time.monotonic() - t, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
