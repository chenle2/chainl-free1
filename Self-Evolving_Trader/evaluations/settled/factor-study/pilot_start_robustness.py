from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import (
    BASE,
    DATA,
    MEASURES,
    QUEUE,
    YEARS,
    portion,
    run,
    settings,
)
from pilot_time_coverage import OUTPUT as PREVIOUS
from pilot_time_coverage import prepare_all, targets
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.start_windows import acceptance, spans

OUTPUT = HOME / "entry-starts-146"
PLAN = OUTPUT.with_suffix(".json")
KEY = "809508e9a584ecc166dd6600dda0da920c829a89db49e78e37b571db473a9613"
SPEC = read(PLAN)["design"]
CHECK = {}


def replay(job, cfg, scales, pieces):
    state = (SPEC["资金"], -1, SPEC["资金"], False)
    nav = [np.array([state[0]])]
    daily = []
    stats = []
    last = None
    for key, start, end in pieces:
        args = portion(key, start, end)
        if last is not None:
            require(args[0][0] == last + 3600, "时间不连续")
        last = args[0][-1]
        location = DATA[key].spans
        a, b = location[start, 0], location[end - 1, 1]
        queue = QUEUE[key][1, a:b]
        factor = scales[key][a:b]
        level = np.zeros(20)
        level[0] = 100.0
        level[10:15] = BASE["缓冲"]
        flags = np.zeros(15)
        status, t, final, pnl, info, curve, count, events = run(
            *args, cfg, *state, True, 1.0, job[0], level, True, 2, 1, flags, queue, 1, False, factor
        )
        require(not status and not level[18] and not flags[8], f"保护异常 {job} {key} {status} {t}")
        require(abs(state[0] + pnl.sum() - final) < 1e-6 and np.nanmin(curve) > 0, "权益不一致")
        require(abs(events[:, 5].sum() - info[:, 2].sum()) < 1e-6, "费用核对失败")
        np.testing.assert_allclose(pnl.sum(1), info[:, 1] - info[:, 0], atol=1e-6, rtol=0)
        opening = events[events[:, 2] == 0]
        if len(opening):
            ix = ((opening[:, 0] - args[0][0]) // 3600).astype(int)
            require((factor[ix, opening[:, 1].astype(int)] > 0).all(), "暂停目标发生交易")
        nav.append(curve)
        daily.append(pnl.sum(1).reshape(-1, 24).sum(1))
        stats.append(
            [info[:, 9].max(), info[:, 7].sum(), info[:, 2].sum(), info[:, 3].sum(), count[10], count[6]]
        )
        state = final, int(info[-1, 14]), info[-1, 15], bool(info[-1, 10])
    curve = np.concatenate(nav)
    days = np.concatenate(daily)
    require(
        abs(days.sum() + SPEC["资金"] - state[0]) < 1e-6 and len(curve) == 1 + len(days) * 1440,
        "日净值未核平",
    )
    totals = np.sum(stats, axis=0)
    totals[0] = max(r[0] for r in stats)
    dd = 100 * np.nanmax(1.0 - curve / np.fmax.accumulate(curve))
    return days, [days.sum(), days.mean() / 24, dd, *totals, days.min()]


def batch(job):
    size, delay, stress, wait = job
    cfg = settings((2, 24, delay, stress, wait))
    cfg[3] = 7.5 if stress else MEASURES["commission"]
    cfg[4] = MEASURES["increment"] + (8.0 if stress else 0)
    masks = [
        {k: np.ones_like(portion(k, 0, 12)[6]) for k in YEARS[1:]},
        {k: targets(k, size, SPEC["规则"][1], SPEC["时刻"]) for k in YEARS[1:]},
    ]
    choices = [(0, 48, 0), (0, 48, 1)]
    for n in range(SPEC["月数"]):
        choices.append((n, SPEC["年度"], 0))
        if n + SPEC["年度"] > 36:
            choices.append((n, SPEC["年度"], 1))
    profiles, daily, full, starts = [], [], [], []
    for start, months, alt in choices:
        path = list(spans(SPEC["首年"], start, months, alt))
        (old, before), (new, after) = [replay(job, cfg, factors, path) for factors in masks]
        delta = new - old
        clipped = delta.sum() - np.maximum(np.sort(delta)[-5:], 0.0).sum()
        if months == 48:
            daily.append(np.stack((old, new)))
            full.append(
                {
                    "delta": delta.sum(),
                    "trimmed": clipped,
                    "draw": after[2] - before[2],
                    "risk": after[3] - before[3],
                }
            )
            for mode, profile in zip(SPEC["规则"], (before, after), strict=True):
                expected = CHECK.get((*job, mode, alt))
                if expected is not None:
                    np.testing.assert_allclose(profile, expected, atol=1e-6, rtol=0)
        elif not alt:
            starts.append(delta.sum())
        profiles.append(
            [
                *job,
                start // 12 + SPEC["首年"],
                start % 12 + 1,
                months,
                alt,
                len(new) * 24,
                *before,
                *after,
                delta.sum(),
                delta.mean() / 24,
                clipped,
                after[2] - before[2],
                after[3] - before[3],
            ]
        )
    outcome = acceptance(full, starts, SPEC["月数"], SPEC["门槛"])
    return profiles, [*job, *outcome], np.stack(daily)


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "已锁定输入变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/start_windows.py"))}
    target = OUTPUT / "proof.json"
    if target.exists():
        prior = read(target)
        require(all(prior[k] == v for k, v in meta.items()), "版本变化")
        require(all(digest(OUTPUT / f) == h for f, h in prior["files"].items()), "归档内容变化")
        print("已核对", OUTPUT)
        return
    prepare_all()
    for r in tab(PREVIOUS / "profiles.csv").itertuples():
        if r.开始时 == 0 and r.规则 in SPEC["规则"]:
            CHECK[r.规模, r.入场, r.高费, r.退出, r.规则, r.名单] = (
                r.净收益,
                r.每小时,
                r.回撤,
                r.日损,
                r.开仓,
                r.手续费,
                r.资金费,
                r.止损,
                r.缺价,
                r.最差日,
            )
    require(len(CHECK) == 36, "前轮基准数量变化")
    jobs = [(float(s), tick, *fees) for s in SPEC["规模"] for tick in SPEC["时点"] for fees in SPEC["费用"]]
    print("独立起点", len(jobs), time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    common = ["规模", "入场", "高费", "退出"]
    metrics = ["净收益", "每小时", "回撤", "日损", "开仓", "手续费", "资金费", "止损", "缺价", "最差日"]
    columns = common + ["开始年", "开始月", "月数", "名单", "小时"]
    columns += [label + field for label in ("原", "新") for field in metrics]
    columns += ["增量", "每小时增量", "去五日", "回撤变化", "日损变化"]
    outcome = common + [
        "改善起点",
        "中位数",
        "最差",
        "最好",
        "正增量",
        "去五日",
        "回撤",
        "日损",
        "中位正",
        "改善数量",
        "通过",
    ]
    files = {}
    for name, fields, values in [
        ("accounts.csv", columns, [row for entry in data for row in entry[0]]),
        ("decisions.csv", outcome, [entry[1] for entry in data]),
    ]:
        require(all(len(v) == len(fields) for v in values), "字段数量异常")
        write_csv(OUTPUT / name, fields, values)
        files[name] = digest(OUTPUT / name)
    np.savez_compressed(OUTPUT / "daily.npz", pnl=np.stack([v[2] for v in data]), jobs=np.asarray(jobs))
    files["daily.npz"] = digest(OUTPUT / "daily.npz")
    frozen(target, {**meta, "files": files, "elapsed": time.monotonic() - t})
    print("复核结束", len(data), time.monotonic() - t, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
