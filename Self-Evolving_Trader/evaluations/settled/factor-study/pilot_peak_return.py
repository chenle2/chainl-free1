from __future__ import annotations
import time
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from numba import njit
from pressure_audit import HOME, tab
from pilot_feedback_exposure import setup, MEASURES
from pilot_start_dates import portion
from pilot_sequence import QUEUE, BASE, run, settings
from pilot_reentry_cohorts import DEST as PRIOR
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv

DEST = HOME / "holding-return-137"
PLAN = DEST.with_suffix(".json")
KEY = "3d91f6e4682edf341a72b78dabc155901c34964f219f013ce170390133aca9f0"
SPEC = read(PLAN)["design"]
EXACT = {}


def initialize():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    setup()
    assert digest(PRIOR / "accounts.csv") == read(PRIOR / "proof.json")["files"]["accounts.csv"]
    for r in tab(PRIOR / "accounts.csv").itertuples():
        if r.四年 or r.开始年 == 2022:
            EXACT[r.规模, r.入场, r.高费, r.退出, r.开始年, r.递补] = (
                r.原利润,
                r.原回撤,
                r.原日损,
                r.原开仓,
                r.原手续费,
                r.原资金费,
            )


@njit(cache=True)
def warnings(clock, spans, quotes, tape, events, delay, threshold, how, risk):
    active = np.zeros((len(clock), 20))
    seen = 0
    count = 0
    for left, right in spans:
        qty = np.zeros(20)
        price = np.zeros(20)
        start = np.zeros(20)
        peak = np.zeros(20)
        flag = np.zeros(20)
        for h in range(left, right):
            for minute in range(60):
                stamp = clock[h] + minute * 60
                if minute == delay:
                    for j in range(20):
                        if abs(qty[j]) < 1.0e-8:
                            continue
                        d = 1 if qty[j] > 0 else -1
                        if not flag[j]:
                            last = quotes[h, minute - 1, j, 3]
                            if not 0.0 < last < np.inf:
                                continue
                            current = d * (last / price[j] - 1.0)
                            passed = peak[j] >= threshold and current <= (1.0 - risk) * peak[j]
                            flow = 0.0
                            if h > left:
                                for k in range(60):
                                    flow += d * (tape[h - 1, k, j, 4] - tape[h - 1, k, j, 3])
                            hit = (
                                (how == 1 and passed)
                                or (how == 2 and passed and flow < 0.0)
                                or (how == 3 and passed and flow >= 0.0)
                                or (how == 4 and stamp - start[j] >= 86400.0)
                            )
                            if hit:
                                flag[j] = d
                                count += 1
                        active[h, j] = flag[j]
                while seen < len(events) and int(events[seen, 0]) == stamp:
                    ev = events[seen]
                    j = int(ev[1])
                    if ev[2] == 0.0:
                        assert abs(qty[j]) < 1.0e-7
                        price[j] = ev[4]
                        peak[j] = 0.0
                        start[j] = stamp
                        flag[j] = 0.0
                    qty[j] += ev[3]
                    if abs(qty[j]) < 1.0e-7:
                        qty[j] = 0.0
                        flag[j] = 0.0
                    seen += 1
                for j in range(20):
                    if not qty[j]:
                        continue
                    value = quotes[h, minute, j, 3]
                    if not 0.0 < value < np.inf:
                        continue
                    move = (value / price[j] - 1.0) * (1.0 if qty[j] > 0.0 else -1.0)
                    peak[j] = max(peak[j], move)
        assert np.max(np.abs(qty)) < 1.0e-6
    assert seen == len(events)
    return active, count


def evaluate(key, job, state, anchor, switch):
    size, delay, cost, wait = job
    how, bar, replace = switch
    cfg = settings((2, 24, delay, cost, wait))
    cfg[3] = 7.5 if cost else MEASURES["commission"]
    cfg[4] = MEASURES["increment"] + (8.0 if cost else 0.0)
    args = list(portion(key, 0, 12))
    factors = np.ones_like(args[6])
    changes = 0
    signals = 0
    if how:
        active, signals = anchor[how, bar]
        blocked = active * args[6] > 0.0
        changes = int(blocked.sum())
        args[6] = np.where(blocked, 0.0, args[6])
        if not replace:
            affected = np.flatnonzero(blocked.any(1))
            factors[affected] = anchor["bought"][affected].astype(float)
    levels = np.zeros(20)
    levels[0] = 100.0
    levels[10:15] = BASE["缓冲"]
    gauge = np.zeros(15)
    statecode, t, last, pnl, info, nav, counts, trade = run(
        *args, cfg, *state, True, 1.0, size, levels, True, 2, 1, gauge, QUEUE[key][1], 1, False, factors
    )
    if statecode:
        raise RuntimeError((key, job, switch, statecode, t))
    assert (
        abs(state[0] + pnl.sum() - last) < 1.0e-6 and not gauge[8] and not levels[18] and np.nanmin(nav) > 0.0
    )
    np.testing.assert_allclose(pnl.sum(1), info[:, 1] - info[:, 0], atol=1.0e-6, rtol=0.0)
    signed = np.zeros_like(args[6])
    for e in trade[trade[:, 2] == 0.0]:
        h = int(e[0] - args[0][0]) // 3600
        signed[h, int(e[1])] = e[3] * e[4]
    if not how:
        anchor["orders"] = trade
        anchor["bought"] = signed != 0.0
        anchor["trades"] = signed
        anchor["income"] = pnl
    before = anchor["trades"]
    change = pnl - anchor["income"]
    stats = [
        info[:, 9].max(),
        info[:, 7].sum(),
        info[:, 2].sum(),
        info[:, 3].sum(),
        counts[10],
        info[:, 4].sum(),
        signals,
        changes,
        ((signed != 0.0) & (before == 0.0)).sum(),
        ((signed == 0.0) & (before != 0.0)).sum(),
        np.maximum(0.0, change).sum(),
        np.minimum(0.0, change).sum(),
        counts[6],
    ]
    return (
        (last, int(info[-1, 14]), info[-1, 15], bool(info[-1, 10])),
        nav,
        pnl.sum(1).reshape(-1, 24).sum(1),
        stats,
    )


def batch(job):
    cases = [(0, 0.0, 0)] + [
        (how, bar, sub)
        for how in (1, 2, 3, 4)
        for bar in (SPEC["盈幅"] if how != 4 else [0.0])
        for sub in (0, 1)
    ]
    records = []
    controls = []
    timeseries = []
    anchors = {}
    for switch in cases:
        how, bar, _ = switch
        last = None
        for y, o in ((2022, 0), (2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1)):
            k = y, o
            if y <= 2023:
                state = (80.0, -1, 80.0, False)
                curves = [np.asarray([80.0])]
                days = []
                stats = []
            if o:
                assert last is not None
                state, curves, days, stats = last
            if y == 2026 and not o:
                last = (state, list(curves), list(days), list(stats))
            if not how:
                anchors[k] = {}
            anchor = anchors[k]
            if how and (how, bar) not in anchor:
                args = portion(k, 0, 12)
                anchor[how, bar] = warnings(
                    args[0], args[1], args[5], args[4], anchor["orders"], job[1], bar, how, SPEC["比率"]
                )
            state, nav, profit, amount = evaluate(k, job, state, anchor, switch)
            if how and switch[2]:
                del anchor[how, bar]
            curves.append(nav)
            days.append(profit)
            stats.append(amount)
            if y not in (2022, 2026):
                continue
            year = 2022 if y == 2022 else 2023
            header = [*job, *switch, year, o]
            curve = np.concatenate(curves)
            returns = np.concatenate(days)
            hours = 24 * len(returns)
            assert hours * 60 + 1 == len(curve)
            net = state[0] - 80.0
            assert abs(net - returns.sum()) < 1.0e-6
            dd = 100.0 * np.nanmax(1.0 - curve / np.fmax.accumulate(curve))
            sums = np.sum(stats, axis=0)
            sums[0] = np.asarray(stats)[:, 0].max()
            reference = EXACT[(*job, year, o)]
            diff = np.subtract([net, dd, *sums[:4]], reference)
            assert abs(diff[0] - sums[10] - sums[11]) < 1.0e-6
            if not how:
                assert abs(diff).max() < 1.0e-6
                controls.append([*header, *diff])
            records.append(
                [
                    *header,
                    hours,
                    net,
                    net / hours,
                    dd,
                    *sums,
                    diff[0],
                    diff[0] / hours,
                    diff[1],
                    diff[4],
                    net - np.sort(returns)[-10:].sum(),
                ]
            )
            if y == 2026:
                timeseries.append(returns)
    return records, controls, np.stack(timeseries)


def main(n):
    t = time.monotonic()
    initialize()
    jobs = [(float(s), *env) for s in SPEC["仓位"] for env in SPEC["环境"]]
    k = (2023, 0)
    args = portion(k, 0, 12)
    sample = {}
    evaluate(k, jobs[0], (80.0, -1, 80.0, False), sample, (0, 0.0, 0))
    warnings(args[0], args[1], args[5], args[4], sample["orders"], 15, 0.02, 1, 0.5)
    print("基准核对", time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        outputs = list(pool.map(batch, jobs))
    records, checks = ([r for out in outputs for r in out[j]] for j in (0, 1))
    key = "规模 入场 高费 退出 动作 盈幅 递补机会 开始年 名单 "
    cols = (
        key
        + "小时 净收益 每小时 回撤 日损 开仓 手续费 资金费 止损 开仓额 触发 改变目标 增加 取消 贡献改善 贡献恶化 缺价 增量 每小时增量 回撤增量 费用增量 去十日"
    )
    check = key + "收益差 回撤差 日损差 开仓差 手续差 资金差"
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, fields, rows in [("profiles", cols, records), ("checks", check, checks)]:
        assert all(len(row) == len(fields.split()) for row in rows)
        f = DEST / (name + ".csv")
        write_csv(f, fields.split(), rows)
        files[f.name] = digest(f)
    f = DEST / "daily.npz"
    np.savez_compressed(f, profits=np.concatenate([v[2] for v in outputs]))
    files[f.name] = digest(f)
    frozen(
        DEST / "proof.json",
        dict(plan=KEY, source=digest(Path(__file__)), duration=time.monotonic() - t, files=files),
    )
    print("持仓复核", len(records), len(checks), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
