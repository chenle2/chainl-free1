from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_allocation_feedback import fit
from pilot_breadth_exit import DATA, QUEUE, YEARS, portion, settings, shortlist
from pilot_carry_window import checks
from pilot_stop_exposure import make_schedules
from pilot_time_coverage import prepare_all
from pressure_audit import HOME

from sim.calendar_windows import full_months, pieces
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.leveraged_day import simulate
from sim.rate_audit import write_csv
from sim.realized_days import streak
from sim.regime_observation import digest

OUTPUT = HOME / "leveraged-calendar-170"
PLAN = OUTPUT.with_suffix(".json")
KEY = "3e61bcb9d6787c34f2bbe5c1e5db33fb00935d7cc5660eed741f854b74bc3ada"
SPEC = read(PLAN)["design"]
INPUTS = {}
CALENDAR = {}
CONFIGS = {}
SPANS = {}


def routing(key, cfg, targets, allowed):
    args = list(portion(key, 0, 12))
    args[6] = targets
    eligible = shortlist(*args[1:8], args[9], cfg)
    ranking = QUEUE[key][1]
    proposed = np.take_along_axis(eligible, ranking, axis=1)
    active = proposed != 0
    require((active.sum(1) <= 2).all(), "超过原始两仓限制")
    sequence = np.zeros((len(targets), 2), dtype=np.int64)
    h, j = np.nonzero(active)
    order = np.cumsum(active, axis=1)[h, j] - 1
    sequence[h, order] = np.sign(proposed[h, j]).astype(int) * (ranking[h, j] + 1)
    return (*args[:6], sequence, allowed)


def setup():
    prepare_all()
    checks()
    fit()
    for entry, *_ in SPEC["执行环境"]:
        cfg = settings((2, 24, entry, 0, 1))
        features = {}
        for k in YEARS[1:]:
            args = portion(k, 0, 12)
            features[k] = None, shortlist(*args[1:8], args[9], cfg)
        schedules = make_schedules(features)
        for k in YEARS[1:]:
            for arm in SPEC["策略"]:
                INPUTS[entry, arm, k] = routing(k, cfg, *schedules[k, arm])
    for alt in (0, 1):
        keys = (*YEARS[1:4], (2026, alt))
        hours = [DATA[k].clock for k in keys]
        lengths = list(map(len, hours))
        series = np.concatenate(hours)
        CALENDAR[alt] = full_months(series, SPEC["时区"])
        require(len(CALENDAR[alt]) == 46, "月份数目异常")
        for label, first, end in CALENDAR[alt]:
            SPANS[alt, label] = [(keys[i], a, b) for i, a, b in pieces(lengths, first, end)]
        CONFIGS[alt] = series


def parameters(environment, leverage, mode, margin, stop):
    entry, cost, slip, lag = SPEC["执行环境"][environment]
    factor = SPEC["固定敞口"] if mode == 0 else SPEC["保证金占比"] * leverage
    return np.array(
        [
            SPEC["资金"],
            leverage,
            factor,
            SPEC["复投"][mode],
            margin,
            SPEC["退出线"],
            stop,
            SPEC["日损比例"],
            entry,
            lag,
            cost / 1e4,
            slip / 1e4,
            SPEC["参与率"],
            SPEC["限价基点"] / 1e4,
            SPEC["时区"] * 3600,
        ],
        dtype=float,
    )


def one(period, alt, arm, cfg, segments):
    begin, end = period
    capital = SPEC["资金"]
    state = np.array([capital, capital, 0.0, capital, 0.0])
    require((end - begin) % 24 == 0, "非整日窗口")
    rows = np.zeros(((end - begin) // 24, 17))
    rows[:, 11] = np.inf
    origin = (CONFIGS[alt][begin] + SPEC["时区"] * 3600) // 86400
    reason = 0
    failure = -1
    for k, first, stop in segments:
        args = INPUTS[int(cfg[8]), arm, k]
        reason, h, minute = simulate(*args, cfg, first, stop, state, origin, rows)
        if reason:
            failure = int(args[0][h] + minute * 60)
            break
    active = rows[:, 1] > 0
    done = rows[active]
    require(not ((~active[:-1]) & active[1:]).any(), "结算日不连续")
    if not reason:
        require(len(done) == len(rows) and abs(rows[:, 13].sum() + capital - state[0]) < 1e-6, "结算金额不符")
        np.testing.assert_allclose(rows[1:, 0], rows[:-1, 1], atol=1e-6, rtol=0)
    return reason, failure, rows, state


def summarize(begin, rows, state, reason, fail):
    active = rows[:, 1] > 0
    nets = rows[:, 13]
    reached = active & (nets >= SPEC["日目标"])
    run, index = streak(reached)
    settled = nets[active]
    complete = reason == 0
    actual = float(settled.sum()) if complete else None
    return [
        int(begin),
        len(nets),
        int(active.sum()),
        reason,
        fail if reason else None,
        actual,
        actual / (len(nets) * 24) if complete else None,
        float(state[4]) * 100 if complete else None,
        int(reached.sum()),
        run,
        int(begin + index * 86400) if run else None,
        int(complete and run >= 30),
        int(complete and reached.all()),
        float(settled.min()) if len(settled) else None,
        float(settled.max()) if len(settled) else None,
        float(np.maximum(SPEC["日目标"] - nets, 0).sum()) if complete else None,
        *rows[:, [5, 6, 3, 4]].sum(0).tolist(),
        float(rows[:, 10].max()),
        float(rows[:, 9].max()),
        float(rows[:, 11].min()) if np.isfinite(rows[:, 11].min()) else None,
        int(rows[:, 16].sum()),
        int((active & (rows[:, 12] == 1) & ~reached).sum()),
    ]


def batch(job):
    arm, env, lev, mode, maintenance, stop = job
    cfg = parameters(env, lev, mode, maintenance, stop)
    records = []
    matrix = []
    for alt in (0, 1):
        for label, a, b in CALENDAR[alt]:
            if alt and label < "2026-01":
                continue
            result = one((a, b), alt, arm, cfg, SPANS[alt, label])
            reason, fail, rows, state = result
            stats = summarize(CONFIGS[alt][a], rows, state, reason, fail)
            records.append([*job, alt, label, *stats])
            matrix.append(np.pad(rows, ((0, 31 - len(rows)), (0, 0)), constant_values=np.nan))
    return records, np.stack(matrix)


def combinations():
    return [
        (a, e, l, q, m, c)
        for a in SPEC["策略"]
        for e in range(len(SPEC["执行环境"]))
        for l in SPEC["杠杆"]
        for q in SPEC["强度"]
        for m in SPEC["维护率"]
        for c in SPEC["止损"]
    ]


def main(workers):
    started = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "历史输入变化",
    )
    meta = {
        "plan": KEY,
        "program": digest(Path(__file__)),
        "engine": digest(Path("sim/leveraged_day.py")),
        "calendar": digest(Path("sim/calendar_windows.py")),
    }
    receipt = OUTPUT / "proof.json"
    if receipt.is_file():
        previous = read(receipt)
        require(all(previous[k] == h for k, h in meta.items()), "程序变化")
        require(all(digest(OUTPUT / f) == h for f, h in previous["files"].items()), "结果变化")
        print("已核验", OUTPUT)
        return
    setup()
    jobs = combinations()
    batch(jobs[0])
    print("按北京时间逐月复算", len(jobs), time.monotonic() - started, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        result = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    labels = "策略 环境 逐仓倍数 资金规则 维护率 止损比例 名单 月份 起点 天数 结清天数 状态 失败时点 结算收益 每小时 回撤 达标天数 最长连续 首日 连续30天 整月通过 最差日 最好日 总缺口 开仓 平仓 手续费 资金费 最大开仓敞口 最深日损 最低保证金余量 保证金拦截 冲击后未达标"
    lines = [r for part, _ in result for r in part]
    require(all(len(v) == len(labels.split()) for v in lines), "字段长度错误")
    require(len(lines) == 57 * len(jobs), "月度账本数量错误")
    write_csv(OUTPUT / "months.csv", labels.split(), lines)
    np.savez_compressed(OUTPUT / "daily.npz", ledger=np.concatenate([data for _, data in result]))
    fields = "日初现金 日终现金 毛额 手续费 资金费 开仓 平仓 名义额 保护次数 日损 敞口 最低余量 退出标记 结算收益 价格拦截 数量拦截 保证金拦截"
    stats = {"0": "完整", "1": "模拟强平", "2": "风险资料缺口", "3": "结算未平仓"}
    files = {k: digest(OUTPUT / k) for k in ("months.csv", "daily.npz")}
    frozen(
        receipt,
        {
            **meta,
            "files": files,
            "codes": stats,
            "fields": fields.split(),
            "elapsed": time.monotonic() - started,
        },
    )
    print("完成", len(lines), time.monotonic() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
