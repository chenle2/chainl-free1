from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_allocation_feedback import OUTPUT as PREVIOUS
from pilot_allocation_feedback import PICKS, allocation, fit, menus
from pilot_breadth_exit import BASE, DATA, QUEUE, YEARS, portion, run
from pilot_carry_window import OUTPUT as SHADOW
from pilot_carry_window import checks
from pilot_joint_feedback import OUTPUT as ANNUAL
from pilot_minimum_orders import matched
from pilot_monthly_feedback import publish
from pilot_start_robustness import OUTPUT as STARTS
from pilot_time_coverage import prepare_all, report, risk_files, simulation
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import read
from sim.monthly_policies import policy_book
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.start_windows import spans

OUTPUT = HOME / "switch-stability-151"
PLAN = OUTPUT.with_suffix(".json")
KEY = "23c91ffdd3931c5f6a70289ddeb78c8673c11fd85d408b01cb481480f3662eb9"
SPEC = read(PLAN)["design"]
CONTROL = {}
PREVIOUS_RUN = {}
PRIMARY = SPEC["方案"].index([5, 90, 1])


def decisions():
    fit()
    calendar = tab(ANNUAL / "annual.csv")
    profiles = tab(SHADOW / "profiles.csv")
    with np.load(SHADOW / "daily.npz", allow_pickle=False) as data:
        results = data["pnl"]
    records = {
        (row.规模, row.入场, row.高费, row.退出, row.规则, row.名单): results[i]
        for i, row in enumerate(profiles.itertuples())
        if row.规则 < 4
    }
    output = []
    start = DATA[2023, 0].clock[0]
    for size in SPEC["规模"]:
        for alt in (0, 1):
            paths = np.stack(
                [
                    np.stack(
                        [
                            records[size, delay, c, w, rule, alt]
                            for delay in SPEC["时点"]
                            for c, w in SPEC["费用"]
                        ]
                    )
                    for rule in range(4)
                ]
            )
            months = []
            for y in range(2023, 2027):
                market = DATA[y, alt if y == 2026 else 0]
                months.extend(int((market.clock[a] - start) // 86400) for a, _ in market.spans)
            for i, (mode, n, lag) in enumerate(SPEC["方案"]):
                choices = np.zeros(48, dtype=np.int64)
                if mode == 9:
                    for y in (2024, 2025, 2026):
                        selected = calendar[(calendar.规模 == size) & (calendar.年份 == y)][
                            ["规则", "窗口"]
                        ].drop_duplicates()
                        require(len(selected) == 1, "年度选择不唯一")
                        method, window = map(int, selected.iloc[0])
                        ix = slice((y - 2023) * 12, (y - 2022) * 12)
                        choices[ix] = PICKS[size, alt, method, window][ix]
                elif mode:
                    choices, _ = policy_book(paths, months, n, lag, mode)
                    if lag == 1 and n == 90:
                        np.testing.assert_array_equal(choices, PICKS[size, alt, mode, n])
                PICKS[size, alt, 100 + i, n] = choices
                for j, v in enumerate(choices):
                    output.append([size, alt, i, mode, n, lag, j + 1, int(start + months[j] * 86400), v])
    return output


def load_controls():
    for r in tab(STARTS / "accounts.csv").itertuples():
        index = (r.开始年 - 2023) * 12 + r.开始月 - 1
        CONTROL[r.规模, r.入场, r.高费, r.退出, index, r.月数, r.名单] = (
            r.原净收益,
            r.原回撤,
            r.原日损,
            r.小时,
        )
    for r in tab(PREVIOUS / "profiles.csv").itertuples():
        if r.规则 in (5, 6) and r.窗口 == 90:
            PREVIOUS_RUN[r.规模, r.入场, r.高费, r.退出, r.规则, r.名单] = (r.净收益, r.回撤, r.日损, r.开仓)
    require(len(CONTROL) == 1960 and len(PREVIOUS_RUN) == 160, "前序对照未对齐")


def start_run(job, cfg, masks, begin, alt):
    state = (SPEC["资金"], -1, SPEC["资金"], False)
    curves = [np.array([state[0]])]
    worst = 0.0
    fees = funding = 0.0
    opened = 0
    for key, lo, hi in spans(2023, begin, 12, alt):
        idx = DATA[key].spans
        a, b = idx[lo, 0], idx[hi - 1, 1]
        args = list(portion(key, lo, hi))
        args[6] = masks[key][0][a:b]
        factors = masks[key][1][a:b]
        ledger = np.zeros(20)
        ledger[0] = 100.0
        ledger[10:15] = BASE["缓冲"]
        verify = np.zeros(15)
        error, stamp, total, pnl, info, nav, stats, trades = run(
            *args,
            cfg,
            *state,
            True,
            1.0,
            job[0],
            ledger,
            True,
            2,
            1,
            verify,
            QUEUE[key][1, a:b],
            1,
            False,
            factors,
        )
        require(not error and not ledger[18] and not verify[8], f"持仓保护失效 {job} {key} {stamp}")
        require(int(stats[5]) == int(info[:, 7].sum()) == int((trades[:, 2] == 0).sum()), "开仓计数差异")
        require(abs(state[0] + pnl.sum() - total) < 1e-6 and np.nanmin(nav) > 0, "分段净值核对失败")
        np.testing.assert_allclose(pnl.sum(1), info[:, 1] - info[:, 0], atol=1e-6, rtol=0)
        require(abs(info[:, 2].sum() - trades[:, 5].sum()) < 1e-6, "手续费不符")
        state = total, int(info[-1, 14]), info[-1, 15], bool(info[-1, 10])
        curves.append(nav)
        worst = max(worst, info[:, 9].max())
        fees += info[:, 2].sum()
        funding += info[:, 3].sum()
        opened += int(info[:, 7].sum())
    net = state[0] - SPEC["资金"]
    curve = np.concatenate(curves)
    dd = 100 * np.nanmax(1 - curve / np.fmax.accumulate(curve))
    original, draw, risk, hours = CONTROL[(*job, begin, 12, alt)]
    require(int(hours) * 60 + 1 == len(curve), "起点区间不符")
    return [
        *job,
        2023 + begin // 12,
        begin % 12 + 1,
        alt,
        hours,
        original,
        net,
        net / hours,
        net - original,
        dd,
        dd - draw,
        worst,
        worst - risk,
        opened,
        fees,
        funding,
    ]


def batch(job):
    cfg, ref, features = simulation(job)
    menu = {k: menus(k, job[0], features[k]) for k in YEARS[1:]}
    rows, assets, daily, pairs, episodes, orders, rolling = [], [], [], [], [], [], []
    for index, (mode, window, lag) in enumerate(SPEC["方案"]):
        current = allocation(job, cfg, ref, features, menu, 100 + index, window) if index else ref
        if index == PRIMARY:
            pairs.extend(r for r in matched(151, job, ref, current) if r[5] != 2022)
        records = report(job, cfg, ref, current, index, window, cfg[7])
        if mode in (5, 6) and lag == 1 and window == 90:
            for alt, row in enumerate(records[0]):
                np.testing.assert_allclose(
                    [row[9], row[11], row[12], row[13]], PREVIOUS_RUN[(*job, mode, alt)], atol=1e-6, rtol=0
                )
        for dst, part in zip((rows, assets, daily, episodes, orders), records, strict=True):
            dst.extend(part)
    masks = {}
    for key in YEARS[1:]:
        year, alt = key
        choice = PICKS[job[0], alt, 100 + PRIMARY, 90]
        parts = []
        for m, (a, b) in enumerate(DATA[key].spans):
            arm = choice[(year - 2023) * 12 + m]
            parts.append(tuple(v[a:b] for v in menu[key][arm]))
        masks[key] = tuple(np.concatenate(items) for items in zip(*parts, strict=True))
    for begin in range(SPEC["月数"]):
        rolling.append(start_run(job, cfg, masks, begin, 0))
        if begin + 12 > 36:
            rolling.append(start_run(job, cfg, masks, begin, 1))
    return rows, assets, np.stack(daily), pairs, episodes, orders, rolling


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(p)) == v for p, v in read(PLAN)["inputs"].items()), "输入变化"
    )
    meta = {"plan": KEY, "script": digest(Path(__file__))}
    archive = OUTPUT / "proof.json"
    original = read(archive) if archive.exists() else None
    destination = OUTPUT
    if original and original["script"] != meta["script"]:
        require(original["plan"] == KEY, "复验前计划变化")
        require(
            all(digest(OUTPUT / f) == h for f, h in (original["files"] | original["risk"]).items()),
            "原归档变化",
        )
        destination = OUTPUT / "recheck"
    if (destination / "proof.json").exists():
        proof = read(destination / "proof.json")
        require(all(proof[k] == v for k, v in meta.items()), "版本变化")
        require(
            all(digest(destination / f) == h for f, h in (proof["files"] | proof["risk"]).items()),
            "文件摘要变化",
        )
        print("已验证", destination)
        return
    load_controls()
    prepare_all()
    checks()
    choices = decisions()
    jobs = [(float(s), tick, *env) for s in SPEC["规模"] for tick in SPEC["时点"] for env in SPEC["费用"]]
    print("验证历史选择", len(choices), time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    destination.mkdir(parents=True, exist_ok=True)
    risk = risk_files(destination, data, "窗口")
    for name, cols, rows in [
        ("choices", "规模 名单 方案 规则 窗口 延迟日 月序 时点 采用", choices),
        (
            "rolling",
            "规模 入场 高费 退出 开始年 开始月 名单 小时 原收益 新收益 每小时 增量 回撤 回撤差 日损 日损差 开仓 手续费 资金费",
            [row for v in data for row in v[6]],
        ),
    ]:
        require(all(len(r) == len(cols.split()) for r in rows), "分析表列数错误")
        path = destination / (name + ".csv")
        write_csv(path, cols.split(), rows)
        risk[path.name] = digest(path)
    publish(destination, data, {**meta, "risk": risk, "elapsed": time.monotonic() - t}, "窗口")
    if original:
        current = read(destination / "proof.json")
        require(current["files"] == original["files"] and current["risk"] == original["risk"], "复验输出差异")
    print("独立起点核验", time.monotonic() - t, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
