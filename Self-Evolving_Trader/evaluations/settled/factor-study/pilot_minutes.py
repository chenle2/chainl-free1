from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import time
import sys
from pressure_replicate_rotation import SOURCES, calibrated
from pressure_shock_orders import STORAGE, WEIGHTS, FEED, PRICES, setup
from pressure_prepared import view_at
from pressure_audit import HOME
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from pilot_minute_engine import run

PLAN = HOME / "micro-budget-108.json"
KEY = "fe0261cfaffbff9fe1ddacf8846cee338adfd79cca14e2bc32af6fa85894fee2"
SPEC = read(PLAN)["design"]
DEST = PLAN.with_suffix("")
SPOT = {}
ORDER = {}


def prepare():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    setup()
    calibrated()
    for key in STORAGE:
        src = STORAGE[key][0]
        observed = []
        names = []
        for m, (a, b) in enumerate(src.spans):
            prices = SOURCES[(*key, m)][5]
            observed.append(np.isfinite(prices[168 : 168 + b - a]) & (prices[168 : 168 + b - a] > 0.0))
            names.append(np.argsort(src.symbols[a], kind="stable"))
        SPOT[key] = np.ascontiguousarray(np.concatenate(observed))
        ORDER[key] = np.ascontiguousarray(names)
        assert SPOT[key].shape == (len(src.clock), 20)
    print("完整月度行情", len(SOURCES), flush=True)


def settings(job):
    strategy, amount, delay, fees, stress = job
    commission, slip = SPEC["费用"][fees]
    return np.asarray(
        [
            strategy,
            amount,
            delay,
            commission,
            slip,
            0.04,
            0.08,
            0.80,
            0.01,
            25.0,
            0.015 if strategy == 6 else 0.005,
            stress,
        ],
        dtype=float,
    )


def annual(key, options, starting, day, reference, stop, record):
    y, o = key
    source = view_at(key, 0.0068 if y == 2022 else 0.0)
    signal = WEIGHTS[y, o, 56][13 if options[0] == 5 else 52]
    data = run(
        source.clock,
        source.spans,
        source.lot,
        source.hour,
        FEED[key],
        PRICES[key],
        signal,
        STORAGE[key][4][8],
        SPOT[key],
        ORDER[key],
        options,
        starting,
        day,
        reference,
        stop,
        record,
    )
    return source, data


def analyze(job):
    options = settings(job)
    records = []
    months = []
    history = []
    summary = []
    errors = []
    daily = []
    trades = []
    campaigns = {}
    for year in range(2022, 2027):
        for alt in range(2 if year == 2026 else 1):
            if year <= 2023:
                initial = 80.0
                day = -1
                prior = initial
                paused = False
            else:
                initial, day, prior, paused = campaigns[year - 1]
            key = year, alt
            detail = job[2] == 15 and job[3] == 0 and job[4] == 1
            src, raw = annual(key, options, initial, day, prior, paused, detail)
            status, t, final, gains, state, nav, count, events = raw
            header = [*job, year, alt]
            if status != 0:
                errors.append([*header, status, int(src.clock[t])])
                return records, months, summary, history, errors, daily, trades
            np.testing.assert_allclose(gains.sum(1), state[:, 1] - state[:, 0], atol=1.0e-6, rtol=0.0)
            assert abs(final - initial - gains.sum()) < 1.0e-6 and np.nanmin(nav) > 0.0
            assert abs(final - state[-1, 1]) < 1.0e-7
            if not alt:
                campaigns[year] = final, int(state[-1, 14]), float(state[-1, 15]), bool(state[-1, 10])
            curve = np.r_[initial, nav]
            actual = curve[60:] / curve[:-60] - 1.0
            high = 100.0 * np.nanmax(1.0 - curve / np.fmax.accumulate(curve))
            n = len(src.clock)
            records.append(
                [
                    *header,
                    n,
                    initial,
                    final,
                    (final - initial) / n,
                    high,
                    100.0 * np.nanmin(actual),
                    state[:, 2].sum(),
                    state[:, 3].sum(),
                    state[:, 4].sum(),
                    state[:, 5].sum(),
                    state[:, 8].max(),
                    state[:, 11].sum() / 60.0,
                    *count,
                ]
            )
            for m, (a, b) in enumerate(src.spans):
                result = gains[a:b].sum(0)
                assert abs(result.sum() - state[b - 1, 1] + state[a, 0]) < 1.0e-6
                months.append(
                    [
                        *header,
                        m + 1,
                        b - a,
                        state[a, 0],
                        state[b - 1, 1],
                        result.sum(),
                        state[a:b, 2].sum(),
                        state[a:b, 3].sum(),
                        state[a:b, 7].sum(),
                        state[a:b, 9].max(),
                        state[a:b, 10].sum() / 60.0,
                    ]
                )
                for j, s in enumerate(src.symbols[a]):
                    history.append([*header, m + 1, s, result[j]])
            for item in events:
                t, j = int(item[0]), int(item[1])
                h = (t - int(src.clock[0])) // 3600
                assert src.clock[h] <= t < src.clock[h] + 3600
                trades.append([*header, t, src.symbols[h, j], *item[2:]])
            assert n % 24 == 0
            net = gains.sum(1).reshape(-1, 24).sum(1)
            for i, value in enumerate(net):
                daily.append([*header, int(src.clock[i * 24]), value])
            if year == 2022:
                continue
            campaigns[key] = (nav.copy(), state.copy(), net.copy(), count.copy())
            if year != 2026:
                continue
            collection = [campaigns[(y, alt if y == 2026 else 0)] for y in range(2023, 2027)]
            sequence = np.r_[80.0, np.concatenate([r[0] for r in collection])]
            dynamics = np.concatenate([r[1] for r in collection])
            days = np.concatenate([r[2] for r in collection])
            all_count = np.stack([r[3] for r in collection])
            assert len(sequence) == 34896 * 60 + 1 and len(days) == 1454
            np.testing.assert_allclose(dynamics[1:, 0], dynamics[:-1, 1], rtol=0.0, atol=1.0e-6)
            assert abs(sequence[-1] - 80.0 - days.sum()) < 1.0e-6
            peak = np.fmax.accumulate(sequence)
            draw = 100.0 * np.nanmax(1.0 - sequence / peak)
            hour = sequence[60:] / sequence[:-60] - 1.0
            rolling = sequence[1440:] / sequence[:-1440] - 1.0
            summary.append(
                [
                    *job,
                    alt,
                    len(dynamics),
                    final,
                    final - 80.0,
                    (final - 80.0) / 34896.0,
                    draw,
                    100.0 * np.nanmin(hour),
                    100.0 * np.nanmin(rolling),
                    float(np.min(days)),
                    float(np.max(days)),
                    int(np.sum(days > 0)),
                    int(np.sum(days < 0)),
                    dynamics[:, 2].sum(),
                    dynamics[:, 3].sum(),
                    dynamics[:, 7].sum(),
                    dynamics[:, 8].max(),
                    dynamics[:, 9].max(),
                    all_count[:, 16].sum(),
                    all_count[:, 6].sum(),
                    all_count[:, 14].sum(),
                    all_count[:, 0].sum(),
                    all_count[:, 2].sum(),
                    all_count[:, 3].sum(),
                    (final - 80.0 - np.sort(days)[-10:].sum()) / 34896.0,
                ]
            )
    return records, months, summary, history, errors, daily, trades


def main(n):
    start = time.time()
    assert 1 <= n <= 28
    prepare()
    jobs = [
        (v, g, d, fee, stress)
        for v in SPEC["方案"]
        for g in SPEC["手数"]
        for d in SPEC["常规分钟"]
        for fee in (0, 1)
        for stress in (1, 3)
    ]
    results = {jobs[0]: analyze(jobs[0])}
    print("首组复算", len(jobs), results[jobs[0]][2], time.time() - start, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        workers = {pool.submit(analyze, k): k for k in jobs[1:]}
        for f in as_completed(workers):
            results[workers[f]] = f.result()
            if len(results) % 12 == 0:
                print("结束", len(results), time.time() - start, flush=True)
    totals, months, summary, assets, failed, daily, trades = (
        [row for job in jobs for row in results[job][i]] for i in range(7)
    )
    head = "方式 每单 进场分钟 高费用 退出等待 "
    info = head + "年 递补 "
    annual = (
        info
        + "小时 期初 期末 每小时 分钟回撤 最差小时 手续费 资金费 开仓金额 平仓金额 最高敞口 持仓小时 门槛拦截 入选 价差拦截 成交不足 额度拦截 开仓数 缺价分钟 同触发分钟 退出不足 平常退出 止损退出 止盈退出 当日停止退出 月末退出 逐仓不足 退市数 当日防护 最大日损 最小权益 最大权益"
    )
    overall = (
        head
        + "递补 小时 期末 净收益 每小时 分钟回撤 最差小时 最差滚动日 最差自然日 最好自然日 盈利日 亏损日 手续费 资金费 开仓数 最大敞口 最大日损 防护天数 缺价分钟 逐仓不足 最小额拦截 价格拦截 成交不足 去十日每小时"
    )
    log = (
        info
        + "时刻 合约 类型 数量 价格 费用 原价或止损 触发或止盈 实现金额 开仓时刻 触发时刻 余额 同方向量 锁定 前仓或限价"
    )
    files = {}
    DEST.mkdir(parents=True, exist_ok=True)
    for title, cols, rows in [
        ("annual", annual, totals),
        ("monthly", info + "月 小时 期初 期末 净收益 手续费 资金费 开仓数 日损最大 停止小时", months),
        ("profiles", overall, summary),
        ("assets", info + "月 合约 净收益", assets),
        ("failed", info + "状态 时刻", failed),
        ("daily", info + "日期 净收益", daily),
        ("trades", log, trades),
    ]:
        assert all(len(r) == len(cols.split()) for r in rows), (title, len(rows[0]), len(cols.split()))
        p = DEST / (title + ".csv")
        write_csv(p, cols.split(), rows)
        files[p.name] = digest(p)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            script=digest(Path(__file__)),
            engine=digest(Path(__file__).with_name("pilot_minute_engine.py")),
            files=files,
            duration=time.time() - start,
        ),
    )
    print("80账户", len(summary), len(totals), len(months), len(failed), len(trades), time.time() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
