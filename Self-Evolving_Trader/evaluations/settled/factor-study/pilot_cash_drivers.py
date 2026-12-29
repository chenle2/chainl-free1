from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import DATA
from pilot_cash_rolling import OUTPUT as PRIOR
from pilot_cash_rolling import summary
from pilot_leveraged_calendar import INPUTS, parameters, setup
from pressure_audit import HOME

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.leveraged_day import simulate
from sim.rate_audit import write_csv
from sim.realized_days import streak
from sim.regime_observation import digest

OUTPUT = HOME / "cash-drivers-172"
PLAN = OUTPUT.with_suffix(".json")
KEY = "538c100dc5f51e60746da2c5a8e4a4ea779fbf15a6c359afd70a59ced4b37d2f"
SPEC = read(PLAN)["design"]
CONTROL = {}


def epoch(text):
    return (date.fromisoformat(text) - date(1970, 1, 1)).days * 86400 - 28800


def scene(row):
    if row[5] == 0:
        if row[16]:
            return "保护前保证金不足"
        if row[14] or row[15]:
            return "限价或交易单位未成交"
        return "无新开仓"
    if row[13] >= SPEC["日目标"]:
        return "达标"
    if row[12] > 0:
        return "退出滑差后未达标"
    if row[13] > 0:
        return "盈利未达目标"
    if row[2] > 0:
        return "计入费用后转亏"
    if row[8]:
        return "单笔保护退出"
    if row[12] < 0:
        return "日损停止"
    return "持仓价格不利"


def simulate_path(args, cfg, a, b, start, initial):
    rows = np.zeros(((b - a) // 24, 17))
    rows[:, 11] = np.inf
    state = np.array([initial, initial, 0.0, initial, 0.0])
    reason, _, _ = simulate(*args, cfg, a, b, state, (start + 28800) // 86400, rows)
    if not reason:
        require(
            abs(rows[:, 13].sum() + initial - state[0]) < 1e-6 and (rows[:, 1] > 0).all(), "逐日终值无法闭合"
        )
    return reason, rows, state


def driver_set(target, active, symbols):
    rows = np.nonzero(target)[0]
    col = np.abs(target[np.nonzero(target)]) - 1
    allowed = active[rows, col] > 0
    return set(symbols[rows[allowed], col[allowed]].tolist())


def batch(item):
    job, alt, start = item
    arm, env, lev, rule, mm, cut = job
    cfg = parameters(env, lev, rule, mm, cut)
    key = (2026, alt)
    a = int(np.searchsorted(DATA[key].clock, start))
    b = a + SPEC["日数"] * 24
    require(
        DATA[key].clock[a] == start and DATA[key].clock[b - 1] == start + SPEC["日数"] * 86400 - 3600,
        "日期不连续",
    )
    args = INPUTS[int(cfg[8]), arm, key]
    reason, baseline, state = simulate_path(args, cfg, a, b, start, SPEC["资金"])
    expected = CONTROL[item]
    require(reason == expected[0], "参考状态不同")
    if not reason:
        np.testing.assert_allclose(summary(baseline, reason, -1, state[4]), expected, rtol=0, atol=1e-6)
    samples = []
    effects = []
    legs = []
    labels = [*job, alt, start]
    names = DATA[key].symbols[a:b]
    selected, allowed = args[6][a:b], args[7][a:b]
    universe = sorted(set(names.ravel().tolist()))
    candidates = driver_set(selected, allowed, names)
    for i, day in enumerate(baseline):
        if day[1] <= 0:
            break
        origin = start + i * 86400
        first = a + i * 24
        stop = first + 24
        status, standalone, _ = simulate_path(args, cfg, first, stop, origin, day[0])
        require(not status, "独立单日不闭合")
        np.testing.assert_allclose(standalone[0], day, atol=1e-6, rtol=0)
        available = driver_set(
            selected[i * 24 : i * 24 + 24], allowed[i * 24 : i * 24 + 24], names[i * 24 : i * 24 + 24]
        )
        samples.append([*labels, origin, scene(day), len(available), *day])
    for name in universe:
        if name not in candidates:
            effects.append(
                [
                    *labels,
                    name,
                    0,
                    reason,
                    None if reason else expected[5],
                    0.0 if not reason else None,
                    expected[2] if not reason else None,
                    expected[3] if not reason else None,
                    0,
                ]
            )
            continue
        restricted = args[7].copy()
        restricted[a:b][names == name] = 0
        proposal = (*args[:7], restricted)
        status, new, _ = simulate_path(proposal, cfg, a, b, start, SPEC["资金"])
        changed = 0
        for i, day in enumerate(baseline):
            if day[1] <= 0:
                break
            first = a + i * 24
            entries = driver_set(
                selected[i * 24 : i * 24 + 24], allowed[i * 24 : i * 24 + 24], names[i * 24 : i * 24 + 24]
            )
            if name not in entries:
                continue
            origin = start + i * 86400
            flag, counter, _ = simulate_path(proposal, cfg, first, first + 24, origin, day[0])
            alternative = counter[0, 13] if not flag else None
            gap = day[13] - alternative if not flag else None
            changed += int(flag != 0 or abs(gap) > 1e-7)
            legs.append(
                [
                    *labels,
                    origin,
                    name,
                    day[0],
                    day[13],
                    flag,
                    alternative,
                    gap,
                    int(day[13] >= 10),
                    int(alternative >= 10) if not flag else None,
                ]
            )
        good = not status
        total = new[:, 13].sum() if good else None
        wins = new[:, 13] >= SPEC["日目标"]
        effects.append(
            [
                *labels,
                name,
                1,
                status,
                total,
                expected[5] - total if not reason and good else None,
                wins.sum() if good else None,
                streak(wins)[0] if good else None,
                changed,
            ]
        )
    return samples, effects, legs


def load():
    with np.load(PRIOR / "windows.npz", allow_pickle=False) as z:
        jobs = z["jobs"]
        intervals = z["starts"]
        statistics = z["grid"]
        for i, v in enumerate(jobs):
            if not (
                v[0] == SPEC["策略"]
                and v[2] in SPEC["杠杆"]
                and v[3] == SPEC["强度"]
                and v[5] == SPEC["保护"]
            ):
                continue
            job = (int(v[0]), int(v[1]), int(v[2]), int(v[3]), float(v[4]), float(v[5]))
            for name in SPEC["日期"]:
                start = epoch(name)
                for j in np.flatnonzero(intervals[:, 0] == start):
                    CONTROL[job, int(intervals[j, 1]), start] = statistics[i, j]
    require(len(CONTROL) == 128, "对照组不完整")


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()),
        "输入未对齐",
    )
    output = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__))}
    if output.exists():
        cert = read(output)
        require(all(cert[k] == v for k, v in meta.items()), "版本变化")
        require(all(digest(OUTPUT / k) == v for k, v in cert["files"].items()), "结果已变")
        print("已验证", OUTPUT)
        return
    load()
    setup()
    initial = next(iter(CONTROL))
    batch(initial)
    print("独立回放移除标的", len(CONTROL), time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(CONTROL)), mp_context=get_context("fork")) as pool:
        result = list(pool.map(batch, CONTROL))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fields = "策略 环境 逐仓倍数 资金规则 维护率 止损比例 名单 起点 "
    schedule = "日初 情形 可选标的 期初 期末 毛额 手续费 资金费 开仓 平仓 开仓额 保护 盘中损失 最大敞口 保证金余量 触发 结算净额 价格限制 数量限制 保证金拦截"
    alternate = "移除标的 可影响 退出状态 移除后净额 保留贡献 移除后达标天数 移除后最长 当日改变数"
    single = "日初 移除标的 原始本金 原始净额 状态 移除后净额 保留贡献 原达标 移除后达标"
    files = {}
    for i, f, labels in [
        (0, "ledger.csv", schedule),
        (1, "assets.csv", alternate),
        (2, "single.csv", single),
    ]:
        data = [v for group in result for v in group[i]]
        header = (fields + labels).split()
        require(all(len(r) == len(header) for r in data), "归因列数变化")
        write_csv(OUTPUT / f, header, data)
        files[f] = digest(OUTPUT / f)
    frozen(output, {**meta, "files": files, "elapsed": time.monotonic() - t})
    print("复核完成", time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
