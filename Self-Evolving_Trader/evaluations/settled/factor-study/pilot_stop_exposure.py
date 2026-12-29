from __future__ import annotations

import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_allocation_feedback import PICKS, fit, menus
from pilot_breadth_exit import BASE, DATA, QUEUE, YEARS, Season, portion, run
from pilot_carry_window import checks
from pilot_delay_attribution import losses
from pilot_minimum_orders import OUTPUT as POSITIONS
from pilot_minimum_orders import matched
from pilot_switch_stability import OUTPUT as PRIOR
from pilot_time_coverage import prepare_all, simulation
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "stop-exposure-153"
PLAN = OUTPUT.with_suffix(".json")
KEY = "bd1bc73df522dd3242c079bea76c8883f604844599098ae07eab1a730825ff62"
SPEC = read(PLAN)["design"]
CONTROL = {}


def make_schedules(features):
    result = {}
    for key in YEARS[1:]:
        year, alt = key
        for index, size, mode in [(1, 1.0, 5), (2, 2.0, 6)]:
            menu = menus(key, size, features[key])
            result[key, 0] = menu[0]
            month = PICKS[size, alt, mode, 90]
            parts = []
            for num, (a, b) in enumerate(DATA[key].spans):
                chosen = month[(year - 2023) * 12 + num]
                parts.append(tuple(v[a:b] for v in menu[chosen]))
            result[key, index] = tuple(np.concatenate(v) for v in zip(*parts, strict=True))
    return result


def replay(size, cfg, decision, arm):
    sessions = {}
    for key in YEARS[1:]:
        year = key[0]
        state = (SPEC["资金"], -1, SPEC["资金"], False) if year == 2023 else sessions[year - 1, 0].end
        args = list(portion(key, 0, 12))
        args[6], scale = decision[key, arm]
        levels = np.zeros(20)
        levels[0] = 100
        levels[10:15] = BASE["缓冲"]
        guard = np.zeros(15)
        error, stamp, equity, pnl, info, nav, counts, events = run(
            *args, cfg, *state, True, 1.0, size, levels, True, 2, 1, guard, QUEUE[key][1], 1, False, scale
        )
        require(
            not error and not guard[8] and not levels[18] and np.nanmin(nav) > 0,
            f"执行异常 {key} {stamp} {error}",
        )
        require(abs(state[0] + pnl.sum() - equity) < 1e-6, "损益不符")
        np.testing.assert_allclose(pnl.sum(1), info[:, 1] - info[:, 0], atol=1e-6, rtol=0)
        require(abs(info[:, 2].sum() - events[:, 5].sum()) < 1e-6, "手续费核对失败")
        opened = events[events[:, 2] == 0]
        h = ((opened[:, 0] - args[0][0]) // 3600).astype(int)
        amount = np.zeros_like(pnl)
        amount[h, opened[:, 1].astype(int)] = opened[:, 3] * opened[:, 4]
        require(
            not amount[scale == 0].any() and abs(abs(amount).sum() - info[:, 4].sum()) < 1e-6,
            "开仓资金核对失败",
        )
        stats = np.array(
            [
                info[:, 9].max(),
                guard[6],
                info[:, 8].max(),
                guard[9],
                counts[5],
                counts[10],
                info[:, 2].sum(),
                info[:, 3].sum(),
                info[:, 4].sum(),
                counts[6],
                counts[16],
                info[:, 11].sum(),
            ]
        )
        require(stats[3] <= SPEC["日损"] + 1e-6 and stats[1] <= 6 * size + 1e-6, "预计风险或单笔名义金额越界")
        final = equity, int(info[-1, 14]), info[-1, 15], bool(info[-1, 10])
        sessions[key] = Season(final, nav, pnl, amount, events, stats)
    return sessions


def compare(keys, primary, control):
    assets = Counter()
    daily = []
    for k in keys:
        extra = primary[k].pnl - control[k].pnl
        daily.append(extra.sum(1).reshape(-1, 24).sum(1))
        for a, b in DATA[k].spans:
            assets.update(dict(zip(DATA[k].symbols[a], extra[a:b].sum(0), strict=True)))
    path = np.concatenate(daily)
    total = path.sum()
    require(abs(sum(assets.values()) - total) < 1e-6, "按币种归因未核平")
    return [
        total,
        total / 34896,
        total - np.maximum(np.sort(path)[-5:], 0).sum(),
        total - max(0, max(assets.values())),
    ]


def batch(job):
    size, delay, stress, wait = job
    cfg, ref, features = simulation((2.0, delay, stress, wait))
    schedule = make_schedules(features)
    anchor = replay(2.0, cfg, schedule, 2)
    rows, days, pairs, breaches, marks = [], [], [], [], []
    for cut in SPEC["距离"]:
        cfg[5] = cut
        raw = replay(size, cfg, schedule, 0)
        for arm in range(3):
            current = replay(size, cfg, schedule, arm) if arm else raw
            if [size, cut] == SPEC["主组"] and arm == SPEC["主策略"]:
                before = {(2022, 0): ref[2022, 0], **anchor}
                after = {(2022, 0): ref[2022, 0], **current}
                pairs.extend(r for r in matched(153, job, before, after) if r[5] != 2022)
            for alt in (0, 1):
                keys = [(2023, 0), (2024, 0), (2025, 0), (2026, alt)]
                data = [current[k] for k in keys]
                nav = np.concatenate([[SPEC["资金"]], *[v.minute for v in data]])
                pnl = np.concatenate([v.pnl.sum(1).reshape(-1, 24).sum(1) for v in data])
                require(
                    len(nav) == 34896 * 60 + 1 and abs(nav[-1] - SPEC["资金"] - pnl.sum()) < 1e-6,
                    "全程净额不一致",
                )
                dd = 100 * np.nanmax(1 - nav / np.fmax.accumulate(nav))
                metrics = np.stack([v.stats for v in data])
                sums = np.r_[metrics[:, :4].max(0), metrics[:, 4:].sum(0)]
                check = (*job, arm, alt)
                if cut == 0.06 and check in CONTROL:
                    np.testing.assert_allclose(
                        [pnl.sum(), dd, sums[0], sums[4], sums[6], sums[7]], CONTROL[check], atol=1e-6, rtol=0
                    )
                rows.append(
                    [
                        *job,
                        arm,
                        cut,
                        alt,
                        pnl.sum(),
                        pnl.mean() / 24,
                        dd,
                        *sums,
                        pnl.min(),
                        *compare(keys, current, anchor),
                        *compare(keys, current, raw),
                    ]
                )
                days.append(pnl)
                report, detail = losses(current, cfg, alt, keys, job, arm, SPEC["日损"])
                breaches.extend([r[:4] + [cut] + r[4:] for r in report])
                marks.extend([r[:4] + [cut] + r[4:] for r in detail])
    return rows, days, pairs, breaches, marks


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()), "输入变化"
    )
    meta = {"plan": KEY, "script": digest(Path(__file__))}
    if (OUTPUT / "proof.json").exists():
        proof = read(OUTPUT / "proof.json")
        require(all(proof[k] == v for k, v in meta.items()), "归档版本变化")
        require(all(digest(OUTPUT / k) == v for k, v in proof["files"].items()), "结果变化")
        print("已核对", OUTPUT)
        return
    for v in tab(PRIOR / "profiles.csv").itertuples():
        if v.规则 == 0 or (v.规则 == 3 and v.规模 == 1) or (v.规则 == 8 and v.规模 == 2):
            arm = {0: 0, 3: 1, 8: 2}[v.规则]
            CONTROL[v.规模, v.入场, v.高费, v.退出, arm, v.名单] = (
                v.净收益,
                v.回撤,
                v.日损,
                v.开仓,
                v.手续费,
                v.资金费,
            )
    prepare_all()
    checks()
    fit()
    jobs = [(float(s), tick, *env) for s in SPEC["规模"] for tick in SPEC["时点"] for env in SPEC["费用"]]
    print("强度与止损核对", len(jobs), time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    headline = "规模 入场 高费 退出 策略 止损距离 名单 净收益 每小时 回撤 日损 最大开仓 最大持仓 风险估计 开仓 止损 手续费 资金费 开仓额 缺价 锁定 持仓分钟 最差日"
    columns = headline.split() + [
        prefix + v for prefix in ("相对参考", "相对同组") for v in ("净增量", "每小时", "去五日", "去一币")
    ]
    files = {}
    for i, name, header in [
        (0, "profiles.csv", columns),
        (2, "positions.csv", list(tab(POSITIONS / "positions.csv").columns)),
        (3, "breaches.csv", []),
        (4, "marks.csv", []),
    ]:
        if not header:
            header = list(tab(PRIOR / name).columns)
            header[4] = "止损距离"
        rows = [r for v in data for r in v[i]]
        require(all(len(r) == len(header) for r in rows), "字段不匹配")
        write_csv(OUTPUT / name, header, rows)
        files[name] = digest(OUTPUT / name)
    np.savez_compressed(OUTPUT / "daily.npz", pnl=np.concatenate([np.stack(v[1]) for v in data]))
    files["daily.npz"] = digest(OUTPUT / "daily.npz")
    frozen(OUTPUT / "proof.json", {**meta, "files": files, "elapsed": time.monotonic() - t})
    print("交叉压力复核", time.monotonic() - t, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
