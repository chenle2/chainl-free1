from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import YEARS
from pilot_cash_drivers import scene
from pilot_cash_rolling import COLS, summary
from pilot_cash_rolling import OUTPUT as WINDOW
from pilot_leveraged_calendar import (
    CALENDAR,
    CONFIGS,
    INPUTS,
    SPANS,
    one,
    parameters,
    summarize,
)
from pilot_leveraged_calendar import OUTPUT as PRIOR
from pilot_minute_archive import OUTPUT as CACHE
from pilot_minute_archive import load_verified
from pressure_audit import HOME, tab

from sim.calendar_windows import pieces
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.opportunity_orders import choose_one, preference
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.slot_cost import without

OUTPUT = HOME / "opportunity-replay-179"
PLAN = OUTPUT.with_suffix(".json")
KEY = "0b6d89ab50d1c4eccc9e0b739392330e6183a938a6862af72673db31d869c560"
SPEC = read(PLAN)["design"]
MODEL = HOME / "opportunity-fit-178"
BEGIN = (date.fromisoformat(SPEC["起始日"]) - date(1970, 1, 1)).days * 86400 - 28800
ARCHIVE = {}
CAL = []
ROLL = []
MONTHS = {}
OLD = {}
RANKING = {}
COLUMNS = []
BANS = {}


def prepare():
    ARCHIVE.update(load_verified(read(PLAN)["inputs"][str(CACHE / "proof.json")], 4))
    with np.load(MODEL / "predictions.npz", allow_pickle=False) as forecasts:
        score = forecasts["scores"]
        eligible = forecasts["eligible"]
        safe = forecasts["safe"]
        stamps = forecasts["clock"]
    for key, v in ARCHIVE.items():
        alt = key[1]
        index = np.searchsorted(stamps, v["clock"])
        np.testing.assert_array_equal(v["clock"], stamps[index])
        prediction = score[:, alt][:, index]
        allowed = eligible[alt, index]
        stable = safe[alt, index]
        for delay in (15, 18):
            base = INPUTS[delay, 0, key]
            BANS[key, delay] = v["symbols"]
            for mode in range(1, len(SPEC["策略"])):
                score_set = preference(mode, base[6], v["weights"], allowed, stable, prediction)
                for phase in SPEC["相位"]:
                    targets, trading = choose_one(
                        v["clock"], score_set, allowed, mode, phase, SPEC["间隔"], SPEC["持有"], 28800
                    )
                    trading *= base[7] > 0
                    targets.setflags(write=False)
                    trading.setflags(write=False)
                    RANKING[key, delay, mode, phase] = targets, trading
    with np.load(WINDOW / "windows.npz", allow_pickle=False) as record:
        prior = record["grid"]
        old_starts = record["starts"]
        valid = old_starts[:, 0] >= BEGIN
        for i, job in enumerate(record["jobs"]):
            arm, env, lev, rule, mm, cut = job
            if arm == 0 and rule == SPEC["资金规则"] and cut == SPEC["保护"] and lev in SPEC["杠杆"]:
                OLD[int(env), int(lev), mm] = prior[i, valid].copy()
        for t, alt in old_starts[valid]:
            keys = (*YEARS[1:4], (2026, alt))
            lengths = [len(ARCHIVE[k]["clock"]) for k in keys]
            a = int(np.searchsorted(CONFIGS[alt], t))
            require(CONFIGS[alt][a] == t, "窗口开始日不匹配")
            segments = [(keys[k], i, j) for k, i, j in pieces(lengths, a, a + 720)]
            ROLL.append((int(t), int(alt), a, a + 720, segments))
    table = tab(PRIOR / "months.csv")
    COLUMNS.extend(table.columns[8:])
    for r in table.itertuples():
        if r.策略 == 0 and r.资金规则 == SPEC["资金规则"] and r.止损比例 == SPEC["保护"]:
            MONTHS[r.环境, r.逐仓倍数, r.维护率, r.名单, r.月份] = r
    for alt in (0, 1):
        for label, a, b in CALENDAR[alt]:
            if CONFIGS[alt][a] >= BEGIN and (not alt or label >= "2026-01"):
                CAL.append((alt, label, a, b))
    require(len(CAL) == 46 and len(OLD) == 12, "月度对照数量有误")


def routes(delay, mode, phase, ban):
    for key in ARCHIVE:
        base = INPUTS[delay, 0, key]
        case, available = RANKING[key, delay, mode, phase] if mode else base[6:]
        if ban:
            case = without(case, BANS[key, delay], SPEC["排除"])
            case.setflags(write=False)
        INPUTS[delay, 90, key] = (*base[:6], case, available)


def run(job):
    env, lev, mm, mode, phase, ban = job
    cfg = parameters(env, lev, SPEC["资金规则"], mm, SPEC["保护"])
    routes(int(cfg[8]), mode, phase, ban)
    monthly = []
    daily = []
    for alt, label, a, b in CAL:
        stamp = int(CONFIGS[alt][a])
        status, fail, days, state = one((a, b), alt, 90, cfg, SPANS[alt, label])
        result = summarize(stamp, days, state, status, fail)
        if not mode and not ban:
            old = MONTHS[env, lev, mm, alt, label]
            require(
                old.状态 == status
                and old.最长连续 == result[9]
                and (status or abs(old.结算收益 - result[5]) < 1e-6),
                "原版控制账户不符",
            )
        monthly.append([*job, alt, label, *result])
        if lev == 3 and mm == 0.05 and phase == 0:
            for i, r in enumerate(days):
                if r[1] <= 0:
                    break
                daily.append([*job, alt, label, stamp + i * 86400, scene(r), *r])
    grid = np.empty((len(ROLL), len(COLS)))
    for i, (_, alt, a, b, segments) in enumerate(ROLL):
        status, fail, days, state = one((a, b), alt, 90, cfg, segments)
        grid[i] = summary(days, status, fail, state[4])
    if not mode and not ban:
        np.testing.assert_array_equal(grid, OLD[env, lev, mm])
    return monthly, daily, grid


def combinations():
    return [
        (e, l, m, i, s, b)
        for e in SPEC["环境"]
        for l in SPEC["杠杆"]
        for m in SPEC["维护率"]
        for i in range(len(SPEC["策略"]))
        for s in (SPEC["相位"] if i else [0])
        for b in (0, 1)
        if not b or (i in SPEC["剔除组"] and m == 0.05 and s == 0)
    ]


def proposals():
    output = {}
    for (key, delay, mode, phase), (targets, enabled) in RANKING.items():
        if phase != 0:
            continue
        prefix = f"{key[0]}-{key[1]}-{delay}-{mode}"
        output[prefix] = np.column_stack([targets[:, 0], enabled.any(1).astype(np.int64)])
    return output


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()),
        "登记输入变化",
    )
    cert = {
        "plan": KEY,
        "script": digest(Path(__file__)),
        "engine": digest(Path("sim/opportunity_orders.py")),
    }
    path = OUTPUT / "proof.json"
    if path.is_file():
        saved = read(path)
        require(
            all(saved[k] == v for k, v in cert.items())
            and all(digest(OUTPUT / f) == h for f, h in saved["files"].items()),
            "输出发生变更",
        )
        print("核对通过")
        return
    prepare()
    jobs = combinations()
    run(jobs[0])
    run(next(job for job in jobs if job[3] == 3))
    launch = time.monotonic()
    print("已核对账户", len(jobs), len(ROLL), launch - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        runs = list(pool.map(run, jobs, chunksize=2))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    header = ["环境", "杠杆", "维护率", "方案", "相位", "剔除", "名单", "月份"]
    columns = [
        "日期",
        "场景",
        "期初",
        "期末",
        "毛收益",
        "手续费",
        "资金费",
        "开仓",
        "平仓",
        "开仓额",
        "保护",
        "最深损失",
        "最大敞口",
        "保证金余量",
        "触发",
        "净收益",
        "价格限制",
        "数量限制",
        "保证金拦截",
    ]
    for i, (file, labels) in enumerate([("months.csv", COLUMNS), ("daily.csv", columns)]):
        rows = [r for results in runs for r in results[i]]
        require(all(len(r) == len(header) + len(labels) for r in rows), "列宽异常")
        write_csv(OUTPUT / file, header + labels, rows)
    amounts = np.stack([result[2] for result in runs])
    np.savez_compressed(
        OUTPUT / "windows.npz", jobs=np.asarray(jobs), starts=np.array([r[:2] for r in ROLL]), grid=amounts
    )
    np.savez_compressed(OUTPUT / "actions.npz", **proposals())
    files = {
        name: digest(OUTPUT / name) for name in ("months.csv", "daily.csv", "windows.npz", "actions.npz")
    }
    frozen(
        path,
        {
            **cert,
            "files": files,
            "months": len(CAL),
            "jobs": len(jobs),
            "windows": len(ROLL),
            "passed": int(amounts[:, :, -1].sum()),
            "prep": launch - t,
            "simulation": time.monotonic() - launch,
        },
    )
    print("达标窗口", int(amounts[:, :, -1].sum()), "形状", amounts.shape, time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
