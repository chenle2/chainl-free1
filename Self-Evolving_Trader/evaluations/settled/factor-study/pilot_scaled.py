from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import sys
import time
import numpy as np
from sim.group_ledger import frozen, read
from sim.basket import utc
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_start_risk import calendar, simulate_month, drawdown, window, load, DEST as PRIOR
from pressure_audit import HOME

DEST = HOME / "scaled-eighty-109"
SPEC = DEST.with_suffix(".json")
KEY = "aaaac52e28db0182633b0d80d4387c8b21fc349b17e069e84eba395a856dbcfb"
PLAN = read(SPEC)["design"]


def evaluate(job):
    amount, delay, group, y, m = job
    equity = 80.0
    summaries = []
    series = [np.array([equity])]
    for yr, o, i in calendar(group, y, m):
        batch, miss = simulate_month((yr, o), i, equity, amount, delay)
        if miss:
            return None, summaries, [*job, yr, i + 1, o, *miss]
        stats, net = batch
        if summaries:
            assert stats[0] == summaries[-1][9]
        assert stats[2] == equity and utc(stats[0])[:7] == f"{yr}-{i + 1:02d}"
        equity = stats[3]
        summaries.append([*job, yr, i + 1, o, *stats])
        series.append(net)
    origin = summaries[0][8]
    end = summaries[-1][9]
    nav = np.concatenate(series)
    assert (end - origin) // 60 == len(nav) - 1
    hours = (end - origin) // 3600
    assert abs(nav[-1] - equity) < 1.0e-5 and np.nanmin(nav) > 0.0
    risk = drawdown(nav, origin)
    loss = np.nanargmin(nav)
    measurements = [v for width in (60, 1440, 43200) for v in window(nav, origin, width)]
    report = [
        *job,
        origin,
        end,
        hours,
        equity,
        (equity - 80.0) / hours,
        100.0 * (nav[loss] / 80.0 - 1.0),
        origin + int(loss) * 60,
        *risk,
        *measurements,
        int(np.isnan(nav).sum()),
        max(r[23] for r in summaries),
        sum(r[14] for r in summaries),
        sum(r[15] for r in summaries),
        sum(r[16] for r in summaries),
        sum(r[17] for r in summaries),
        sum(r[18] for r in summaries),
        sum(r[19] for r in summaries),
        max(r[24] for r in summaries),
        min(r[25] for r in summaries),
    ]
    return report, summaries, None


def main(n):
    started = time.time()
    assert (
        1 <= n <= 40
        and digest(SPEC) == KEY
        and all(digest(Path(f)) == v for f, v in read(SPEC)["inputs"].items())
    )
    load()
    samples = [("原名单", 2023, 1), ("末年替换", 2023, 1), ("早期", 2022, 1)]
    samples.extend(("滚动", y, m) for y in range(2023, 2026) for m in range(1, 13))
    jobs = [
        (amount, lag, *choice)
        for amount in reversed(PLAN["金额"])
        for lag in PLAN["延迟"]
        for choice in samples
    ]
    results = {jobs[0]: evaluate(jobs[0])}
    print("核对初始金额", jobs[0], results[jobs[0]][0][:13], time.time() - started, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        work = {pool.submit(evaluate, job): job for job in jobs[1:]}
        for f in as_completed(work):
            results[work[f]] = f.result()
            if len(results) % 60 == 0:
                print("完成", len(results), time.time() - started, flush=True)
    profiles = [results[k][0] for k in jobs if results[k][0] is not None]
    months = [x for k in jobs for x in results[k][1]]
    failed = [results[k][2] for k in jobs if results[k][2] is not None]

    assert len(profiles) + len(failed) == len(jobs) == 624
    if not failed:
        assert len(months) == 8640
    header = "上限 延迟 样本 开始年 开始月 "
    times = " ".join(f"最差{v} 窗口{v} 连续{v} 缺少端点{v}" for v in ["小时", "日", "月"])
    schema = (
        header
        + "起始 截止 小时 期末 每小时 初始亏损 初始亏损时点 回撤 最高时点 低点 恢复时点 恢复小时 下跌小时 回撤金额 "
        + times
        + " 缺少分钟 最大敞口 成交金额 执行支出 资金费 成交数 部分成交 未成交 核对差 最低压力"
    )
    detail = (
        header
        + "年 月 递补 起始 截止 期初 期末 小时 每小时 成交金额 执行支出 资金费 成交数 部分成交 未成交 未成交额 最低估值 缺少分钟 最大敞口 核对差 最低压力"
    )
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, head, items in [
        ("profiles", schema, profiles),
        ("months", detail, months),
        ("failures", header + "年 月 递补 状态 时刻 合约", failed),
    ]:
        assert all(len(row) == len(head.split()) for row in items), name
        output = DEST / (name + ".csv")
        write_csv(output, head.split(), items)
        files[output.name] = digest(output)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            program=digest(Path(__file__)),
            earlier=digest(PRIOR / "proof.json"),
            files=files,
            seconds=time.time() - started,
        ),
    )
    print("完整账户、月份与未完成", len(profiles), len(months), len(failed), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
