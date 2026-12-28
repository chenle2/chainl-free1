from __future__ import annotations
import time
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from pilot_start_dates import initialize, portion, BASE, DATA
from pilot_guarded_entries import DEST as PRIOR
from pilot_capped import settings
from pilot_sequence_engine import run
from pressure_audit import HOME, tab
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.group_ledger import frozen, read

DEST = HOME / "entry-sequence-125"
PLAN = DEST.with_suffix(".json")
KEY = "4fa94e44124570aeac107b3d466f51f4617f153f1076a8c0816eaed45057d735"
SPEC = read(PLAN)["design"]
QUEUE = {}
SCALE = {}
EXACT = {}


def ordering(key):
    src = DATA[key]
    signals = portion(key, 0, 12)
    tape, demand = signals[4], signals[6]
    n = len(demand)
    queue = np.empty((7, n, 20), dtype=np.int64)
    first = np.arange(20)
    for a, b in src.spans:
        assert np.all(src.symbols[a:b] == src.symbols[a])
        alpha = np.argsort(src.symbols[a], kind="stable")
        volume = np.nan_to_num(tape[a:b, :, :, 3:5], nan=0.0).sum((1, 3))
        daily = np.zeros_like(volume)
        volatility = np.full_like(volume, np.inf)
        windows = np.lib.stride_tricks.sliding_window_view(volume, 24, axis=0)
        daily[24:] = windows[:-1].sum(2)
        close = tape[a:b, -1, :, 0]
        ok = (close > 0) & np.isfinite(close)
        series = np.log(np.where(ok, close, np.nan))
        returns = np.diff(series, axis=0)
        rolling = np.lib.stride_tricks.sliding_window_view(returns, 24, axis=0).std(2)
        volatility[25:] = np.where(np.isfinite(rolling[:-1]), rolling[:-1], np.inf)
        magnitude = np.round(abs(demand[a:b]), 10)
        queue[0, a:b] = first
        queue[1, a:b] = alpha[np.argsort(-magnitude[:, alpha], kind="stable", axis=1)]
        queue[2, a:b] = queue[1, a:b, ::-1]
        queue[3, a:b] = alpha
        queue[4, a:b] = alpha[np.argsort(-daily[:, alpha], kind="stable", axis=1)]
        queue[5, a:b] = alpha[np.argsort(volatility[:, alpha], kind="stable", axis=1)]
        queue[6, a:b] = queue[1, a:b]
    assert np.all(np.sort(queue, axis=2) == first)
    return queue


def prepare():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    initialize()
    assert digest(PRIOR / "paths.csv") == read(PRIOR / "proof.json")["files"]["paths.csv"]
    for r in tab(PRIOR / "paths.csv").itertuples():
        if (r.四年 or r.年 == 2022) and r.距离 == 0.06:
            EXACT[r.方式, r.名义倍数, r.约束, r.进场分钟, r.高费用, r.退出等待, r.年, r.递补] = [
                r.净收益,
                r.回撤,
                r.最大日损,
                r.开仓,
                r.停机,
                r.手续费,
                r.资金费,
                r.风险拒绝,
            ]
    for key in DATA:
        QUEUE[key] = ordering(key)
        SCALE[key] = np.ones((len(DATA[key].clock), 20))


def period(key, job, state, record, factors):
    mode, mult, protection, order, gate, delay, cost, wait = job
    cfg = settings((2, 24, delay, cost, wait))
    levels = np.zeros(20)
    levels[0] = 100.0
    levels[10:15] = BASE["缓冲"]
    diag = np.zeros(15)
    args = portion(key, 0, 12)
    result = run(
        *args,
        cfg,
        *state,
        record,
        1.0,
        mult,
        levels,
        True,
        mode,
        protection,
        diag,
        QUEUE[key][order],
        gate,
        order == 6,
        factors,
    )
    status, t, cash, profit, info, nav, count, events = result
    if status:
        raise RuntimeError((job, key, int(args[0][t]), status))
    np.testing.assert_allclose(profit.sum(1), info[:, 1] - info[:, 0], rtol=0.0, atol=1.0e-6)
    assert abs(cash - state[0] - profit.sum()) < 1.0e-6 and abs(cash - info[-1, 13]) < 1.0e-6
    assert np.nanmin(nav) > 0.0 and levels[18] == 0 and (not protection or diag[8] == 0)
    if record:
        assert abs(events[:, 5].sum() - info[:, 2].sum()) < 1.0e-6
        assert len(events[events[:, 2] == 0]) == info[:, 7].sum()
    new = (cash, int(info[-1, 14]), float(info[-1, 15]), bool(info[-1, 10]))
    return new, profit, info, nav, count, events, levels, diag


def trial(job):
    mode, mult, guard, order, gate, delay, cost, wait = job
    reports = []
    names = []
    entries = []
    deltas = []
    outcomes = []
    prior = None
    full = (delay, cost, wait) == (15, 0, 1)
    for year, alt in [(2022, 0), (2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1)]:
        k = year, alt
        src = DATA[k]
        if year <= 2023:
            state = (80.0, -1, 80.0, False)
            curves = [np.array([80.0])]
            metrics = []
            days = []
        if alt:
            assert prior is not None
            state, curves, metrics, days = prior
        if year == 2026 and not alt:
            prior = (state, list(curves), list(metrics), list(days))
        detail = full and not alt and order in (0, 1, 2, 6)
        state, pnl, info, nav, count, events, levels, d = period(k, job, state, detail, SCALE[k])
        if detail:
            for e in events:
                idx = (int(e[0]) - int(src.clock[0])) // 3600
                sym = src.symbols[idx, int(e[1])]
                entries.append([*job, year, sym, int(e[0]), int(e[2]), e[3], e[4], e[5], int(e[9]), e[8]])
        if full:
            for m, (left, right) in enumerate(src.spans):
                for j, asset in enumerate(src.symbols[left]):
                    net = pnl[left:right, j]
                    if np.any(net != 0.0):
                        names.append(
                            [*job, year, alt, m + 1, asset, net.sum(), net.min(), net.max(), len(net)]
                        )
        curves.append(nav)
        days.append(pnl.sum(1).reshape(-1, 24).sum(1))
        metrics.append(
            [
                info[:, 9].max(),
                info[:, 7].sum(),
                count[16],
                info[:, 2].sum(),
                info[:, 3].sum(),
                d[2],
                d[5],
                d[6],
                d[8],
                d[9],
                d[10],
                d[11],
                d[12],
                count[6],
                levels[0],
                levels[8],
                levels[18],
                count[2],
                count[3],
                count[4],
                count[10],
            ]
        )
        if year not in (2022, 2026):
            continue
        curve = np.concatenate(curves)
        daily = np.concatenate(days)
        hours = (len(curve) - 1) // 60
        total = state[0] - 80.0
        assert len(daily) * 24 == hours and abs(daily.sum() - total) < 1.0e-6
        draw = 100.0 * np.nanmax(1.0 - curve / np.fmax.accumulate(curve))
        low = 100.0 * np.nanmin(curve[1440:] / curve[:-1440] - 1.0)
        amount = np.array(metrics)
        sumcols = amount.sum(0)
        for col in [0, 7, 9, 15]:
            sumcols[col] = amount[:, col].max()
        sumcols[14] = amount[:, 14].min()
        y = 2022 if year == 2022 else 2023
        header = [*job, y, alt]
        if not order and not gate:
            old = EXACT[mode, mult, guard, delay, cost, wait, y, alt]
            diff = np.subtract([total, draw, *sumcols[:6]], old)
            assert abs(diff).max() < 1.0e-6
            deltas.append([*header, *diff])
        reports.append(
            [*header, hours, total, total / hours, draw, low, *sumcols, total - np.sort(daily)[-10:].sum()]
        )
        if year == 2026:
            outcomes.append(daily)
    return reports, names, entries, deltas, np.stack(outcomes)


def main(n):
    t = time.monotonic()
    prepare()
    jobs = [
        (mode, float(mult), guard, order, gate, *env)
        for mode, mult, guard in SPEC["参数"]
        for order in range(len(SPEC["优先"]))
        for gate in SPEC["门槛"]
        for env in SPEC["环境"]
    ]
    result = {jobs[0]: trial(jobs[0])}
    print("既有方案对照", len(jobs), time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        pending = {pool.submit(trial, job): job for job in jobs[1:]}
        for f in as_completed(pending):
            result[pending[f]] = f.result()
            if len(result) % 60 == 0:
                print("进度", len(result), time.monotonic() - t, flush=True)
    summary, assets, entries, checks = ([v for job in jobs for v in result[job][i]] for i in range(4))
    base = "方式 名义倍数 约束 顺序 标记门槛 进场分钟 高费用 退出等待 "
    group = base + "起始年 递补 "
    output = (
        group
        + "小时 净收益 每小时 回撤 最差日 最大日损 开仓 停机 手续费 资金费 风险拒绝 开仓额 最大一笔 超额开仓 计划损失 标记拒绝 双入场 成交拒绝 缺失分钟 最低余量 最高实际倍数 穿透 价格拒绝 规模拒绝 额度限制 止损 去十日"
    )
    stock = base + "年 递补 月 合约 净收益 最低小时 最高小时 小时"
    events = base + "年 合约 时间 类型 数量 价格 手续费 开仓时间 实现金额"
    compare = group + "收益差 回撤差 日损差 开仓差 停机差 手续差 资金差 拦截差"
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}
    for label, cols, rows in [
        ("profiles", output, summary),
        ("assets", stock, assets),
        ("entries", events, entries),
        ("checks", compare, checks),
    ]:
        assert all(len(r) == len(cols.split()) for r in rows), label
        f = DEST / (label + ".csv")
        write_csv(f, cols.split(), rows)
        files[f.name] = digest(f)
    daily = DEST / "daily.npz"
    np.savez_compressed(daily, settings=np.asarray(jobs), days=np.stack([result[job][4] for job in jobs]))
    files[daily.name] = digest(daily)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            engine=digest(Path(__file__).with_name("pilot_sequence_engine.py")),
            files=files,
            duration=time.monotonic() - t,
        ),
    )
    print("执行次序比较", len(summary), len(assets), len(entries), len(checks), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
