from __future__ import annotations
import time
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from pilot_start_dates import initialize, portion, spans_of, BASE, EXACT
from pilot_capped import settings
from pilot_guard_engine import run
from pressure_audit import HOME
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.group_ledger import frozen, read

DEST = HOME / "entry-risk-122"
PLAN = DEST.with_suffix(".json")
KEY = "9d058a14c83a3b2fb9e259e4fb74b7a77280a14093293855d41fb410d0ca12e7"
SPEC = read(PLAN)["design"]


def path(job, case):
    mode, mult, guard, stop, delay, cost, exit_delay = job
    diagnostic = np.zeros(10)
    year, month, variant, entire = case
    header = [*job, year, month + 1, variant, entire]
    options = settings((2, 24, delay, cost, exit_delay))
    options[7] = SPEC["触发"]
    options[5] = stop
    state = (float(SPEC["初始"]), -1, float(SPEC["初始"]), False)
    values = [np.array([state[0]])]
    daily = 0.0
    additions = np.zeros(8)
    levels = np.zeros(20)
    levels[0] = 100.0
    levels[10:15] = BASE["缓冲"]
    first, last = 0, 0
    for y, o, start, until in spans_of(year, month, variant, entire):
        frame = portion((y, o), start, until)
        clock = frame[0]
        if not first:
            first = int(clock[0])
        if last:
            assert int(clock[0]) == last
        last = int(clock[-1]) + 3600
        status, t, final, result, account, nav, stats, _ = run(
            *frame, options, *state, False, 1, mult, levels, True, mode, guard, diagnostic
        )
        if status:
            return None, [*header, int(clock[t]), status, final], None
        np.testing.assert_allclose(result.sum(1), account[:, 1] - account[:, 0], atol=1.0e-6, rtol=0.0)
        assert (
            abs(final - state[0] - result.sum()) < 1.0e-6 and np.nanmin(nav) > 0.0 and account[-1, 12] == 0.0
        )
        assert abs(final - account[-1, 13]) < 1.0e-6
        values.append(nav)
        daily = max(daily, np.max(account[:, 9]))
        additions += np.array(
            [
                stats[16],
                stats[4],
                stats[6],
                account[:, 7].sum(),
                account[:, 2].sum(),
                account[:, 3].sum(),
                account[:, 11].sum(),
                stats[10],
            ]
        )
        state = (final, int(account[-1, 14]), account[-1, 15], bool(account[-1, 10]))
    total = np.concatenate(values)
    hours = (last - first) // 3600
    assert hours * 60 + 1 == len(total)
    assert hours == 34896 if entire else hours in (8760, 8784)
    net = total[-1] - total[0]
    dd = 100.0 * np.nanmax(1.0 - total / np.fmax.accumulate(total))
    loss = 100.0 * np.nanmin(total[1440:] / total[:-1440] - 1.0)
    positive = int(np.sum(np.diff(total[::1440]) > 0.0))
    trough = np.nanmin(total)
    check = None
    if entire and (mode == 0 or mode == 2) and guard == 0 and stop == 0.06:
        prior = EXACT[mult, 1, delay, cost, exit_delay, variant]
        diff = np.subtract([net, dd, daily, additions[3], additions[1], levels[0]], prior)
        assert np.max(abs(diff)) < 1.0e-6
        check = [*job, variant, *diff]
    return (
        [
            *header,
            first,
            last,
            hours,
            net,
            net / hours,
            dd,
            trough,
            daily,
            loss,
            positive,
            *additions,
            levels[8],
            levels[9],
            levels[0],
            int(levels[6]),
            levels[5],
            *levels[15:],
            *diagnostic,
        ],
        None,
        check,
    )


def batch(job):
    cases = [
        (2022, 0, 0, 0),
        *((y, m, 0, 0) for y in range(2023, 2026) for m in range(12)),
        (2023, 0, 0, 1),
        (2023, 0, 1, 1),
    ]
    return [path(job, case) for case in cases]


def main(n):
    t = time.monotonic()
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    initialize()
    policies = [(0, 1.0), *((mode, size) for mode in (1, 2) for size in SPEC["倍数"] if size > 1)]
    jobs = [
        (mode, size, guard, stop, *env)
        for mode, size in policies
        for guard in (0, 1)
        for stop in SPEC["保护"]
        for env in SPEC["环境"]
    ]
    path(jobs[0], (2023, 0, 0, 1))
    completed = {}
    print("基准校对成功", len(jobs), time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        pending = {pool.submit(batch, job): job for job in jobs}
        for f in as_completed(pending):
            completed[pending[f]] = f.result()
            if len(completed) % 6 == 0:
                print("进度", len(completed), time.monotonic() - t, flush=True)
    data, bad, checks = ([r[j] for key in jobs for r in completed[key] if r[j] is not None] for j in range(3))
    base = "方式 名义倍数 约束 距离 进场分钟 高费用 退出等待 "
    group = base + "年 月 递补 四年 "
    result = (
        group
        + "开始 结束 小时 净收益 每小时 回撤 最低权益 最大日损 最差滚动日 盈利日 停机 额度限制 缺失分钟 开仓 手续费 资金费 持仓分钟 止损 最高实际倍数 最高占用 最低剩余比例 首次风险 缺失标记 压力005 压力010 压力025 压力050 压力100 缩减 信号减额 风险拒绝 价格拒绝 放大笔数 开仓额 单笔最高 最大超额 超额开仓 预计损失"
    )
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}
    for label, names, rows in [
        ("paths", result, data),
        ("failed", group + "时间 类型 权益", bad),
        ("checks", base + "递补 净收益差 回撤差 日损差 开仓差 限制差 最低剩余比例差", checks),
    ]:
        assert all(len(r) == len(names.split()) for r in rows)
        f = DEST / (label + ".csv")
        write_csv(f, names.split(), rows)
        files[f.name] = digest(f)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            engine=digest(Path(__file__).with_name("pilot_guard_engine.py")),
            files=files,
            duration=time.monotonic() - t,
        ),
    )
    print("可用风险", len(data), len(bad), len(checks), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
