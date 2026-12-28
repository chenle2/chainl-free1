from __future__ import annotations
import time
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from pilot_feedback_exposure import setup, scale_of, OUTPUT as PRIOR, MEASURES
from pilot_start_dates import portion, spans_of, DATA
from pilot_sequence import QUEUE, BASE, settings, run
from pressure_audit import HOME, tab
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv

DEST = HOME / "gain-concentration-135"
PLAN = DEST.with_suffix(".json")
KEY = "6c4d9b84c4d4690d0503ee69a1e554fcee79141ba0a18dd0bbe4ad02a237d273"
SPEC = read(PLAN)["design"]
REF = {}


def initialize():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == h for k, h in read(PLAN)["inputs"].items())
    setup()
    assert read(PRIOR / "proof.json")["files"]["profiles.csv"] == digest(PRIOR / "profiles.csv")
    for r in tab(PRIOR / "profiles.csv").itertuples():
        if r.剔除 or (r.动作, r.窗口) not in [(0, 0), (4, 1)]:
            continue
        REF[r.上限, r.入场, r.高费, r.等待, r.起始年, r.递补, int(r.动作 == 4)] = (
            r.净收益,
            r.回撤,
            r.日损,
            r.开仓,
            r.手续费,
            r.资金费,
        )
    np.testing.assert_allclose(
        [MEASURES["commission"], MEASURES["increment"]], SPEC["模拟成本"], rtol=0.0, atol=1.0e-8
    )


def compute(key, start, end, job, state, factors):
    size, delay, high, wait = job
    cfg = settings((2, 24, delay, high, wait))
    cfg[3] = 7.5 if high else MEASURES["commission"]
    cfg[4] = MEASURES["increment"] + (8.0 if high else 0.0)
    args = portion(key, start, end)
    source = DATA[key]
    a, b = source.spans[start, 0], source.spans[end - 1, 1]
    feed = QUEUE[key][1, a:b]
    margin = np.zeros(20)
    margin[0] = 100.0
    margin[10:15] = BASE["缓冲"]
    counts = np.zeros(15)
    signals = np.broadcast_to(factors[:, None], (len(factors), 20)).copy()
    err, stamp, final, pnl, info, nav, statistics, orders = run(
        *args, cfg, *state, True, 1.0, size, margin, True, 2, 1, counts, feed, 1, False, signals
    )
    if err:
        raise RuntimeError((job, key, start, end, err, stamp))
    assert not counts[8] and not margin[18] and np.nanmin(nav) > 0.0
    assert abs(final - state[0] - pnl.sum()) < 1.0e-6 and abs(final - info[-1, 13]) < 1.0e-6
    np.testing.assert_allclose(pnl.sum(1), info[:, 1] - info[:, 0], atol=1.0e-6, rtol=0.0)
    fills = np.zeros_like(pnl)
    costs = np.zeros_like(pnl)
    exits = np.zeros_like(pnl)
    for e in orders:
        i = (int(e[0]) - int(args[0][0])) // 3600
        j = int(e[1])
        costs[i, j] += e[5]
        if not e[2]:
            fills[i, j] += e[3] * e[4]
        else:
            exits[i, j] += 1
    assert abs(abs(fills).sum() - info[:, 4].sum()) < 1.0e-6 and abs(costs.sum() - info[:, 2].sum()) < 1.0e-6
    assert not np.any(fills[factors == 0])
    return (final, int(info[-1, 14]), info[-1, 15], bool(info[-1, 10])), nav, pnl, info, fills, costs, exits


def test(job, trial):
    size = job[0]
    first, month, alt, long = trial
    records = [(first, 0, 0, 12)] if first == 2022 else spans_of(*trial)
    state = [(80.0, -1, 80.0, False)] * 2
    curves = [[np.array([80.0])] for _ in range(2)]
    stats = [[], []]
    flows = []
    tick = []
    changes = []
    prior = np.empty(0)
    start_sec = stop_sec = 0
    for y, o, left, right in records:
        key = y, o
        src = DATA[key]
        a, b = src.spans[left, 0], src.spans[right - 1, 1]
        now = int(src.clock[a])
        if stop_sec:
            assert stop_sec == now
        if not start_sec:
            start_sec = now
        stop_sec = int(src.clock[b - 1]) + 3600
        base = compute(key, left, right, job, state[0], np.ones(b - a))
        hourly = base[2].sum(1)
        adjusted = scale_of(size, 4, 1, b - a, (prior, hourly))
        merged = np.concatenate([prior, hourly])
        probes = np.arange(b - a) + len(prior) - 2
        expected = np.where(probes < 0, 1.0 / size, np.where(merged[np.maximum(0, probes)] > 0.0, 0.0, 1.0))
        np.testing.assert_allclose(adjusted, expected, atol=1.0e-12, rtol=0.0)
        prior = merged[-25:]
        new = compute(key, left, right, job, state[1], adjusted)
        for j, r in enumerate([base, new]):
            current, nav, pnl, info, trades, fees, exits = r
            state[j] = current
            curves[j].append(nav)
            stats[j].append(
                [
                    info[:, 9].max(),
                    info[:, 7].sum(),
                    info[:, 2].sum(),
                    info[:, 3].sum(),
                    info[:, 4].sum(),
                    info[:, 5].sum(),
                    info[:, 10].sum(),
                    info[:, 11].sum(),
                    exits.sum(),
                ]
            )
        daily = np.stack([r[2].sum(1).reshape(-1, 24).sum(1) for r in [base, new]])
        flows.append(daily)
        if long:
            change = new[2] - base[2]
            for m in range(left, right):
                low, high = src.spans[m]
                section = slice(low - a, high - a)
                for j, name in enumerate(src.symbols[low]):
                    before = base[4][section, j]
                    after = new[4][section, j]
                    diff = change[section, j]
                    if not np.any(diff) and not np.any(before) and not np.any(after):
                        continue
                    changes.append(
                        [
                            *job,
                            alt,
                            y,
                            m + 1,
                            name,
                            base[2][section, j].sum(),
                            new[2][section, j].sum(),
                            diff.sum(),
                            np.sum(abs(before)),
                            np.sum(abs(after)),
                            base[5][section, j].sum(),
                            new[5][section, j].sum(),
                            int(((before == 0) & (after != 0)).sum()),
                            int(((before != 0) & (after == 0)).sum()),
                            int((abs(before - after) > 1.0e-7).sum()),
                        ]
                    )
            if job[1:] == (15, 0, 1) and alt == 0:
                for i in np.flatnonzero(
                    (np.max(abs(new[4] - base[4]), axis=1) > 1.0e-7) | (np.max(abs(change), axis=1) > 1.0e-8)
                ):
                    tick.append(
                        [
                            *job,
                            int(src.clock[a + i]),
                            float(merged[probes[i]]) if probes[i] >= 0 else None,
                            adjusted[i],
                            base[4][i].sum(),
                            new[4][i].sum(),
                            base[2][i].sum(),
                            new[2][i].sum(),
                            change[i].sum(),
                        ]
                    )
    header = [*job, first, month + 1, alt, long]
    days = np.concatenate(flows, axis=1)
    hours = (stop_sec - start_sec) // 3600
    diff = days[1] - days[0]
    assert hours == 24 * len(diff)
    result = []
    checks = []
    for j in (0, 1):
        curve = np.concatenate(curves[j])
        assert len(curve) == hours * 60 + 1
        gain = state[j][0] - 80.0
        assert abs(days[j].sum() - gain) < 1.0e-6
        draw = 100.0 * np.nanmax(1.0 - curve / np.fmax.accumulate(curve))
        lowest = 100.0 * np.nanmin(curve[1440:] / curve[:-1440] - 1.0)
        account = np.asarray(stats[j])
        total = account.sum(0)
        total[0] = account[:, 0].max()
        reports = [gain, draw, *total[:4]]
        if size > 1.0 and (long or first == 2022):
            delta = np.subtract(reports, REF[(*job, first, alt, j)])
            assert np.max(abs(delta)) < 1.0e-6
            checks.append([*header, j, *delta])
        result.extend([gain, gain / hours, draw, lowest, *total])
    increment = diff.sum()
    assert abs(increment - (result[13] - result[0])) < 1.0e-6
    assert not long or abs(sum(v[10] for v in changes) - increment) < 1.0e-6
    rank = np.sort(diff)
    profile = [
        *header,
        start_sec,
        stop_sec,
        hours,
        *result,
        increment,
        increment / hours,
        np.maximum(diff, 0.0).sum(),
        np.minimum(diff, 0.0).sum(),
        increment - rank[-1],
        increment - rank[-5:].sum(),
        increment - rank[-10:].sum(),
        int((diff > 1.0e-7).sum()),
        int((diff < -1.0e-7).sum()),
    ]
    return profile, checks, changes, tick, days if long else None


def batch(job):
    cases = [(2022, 0, 0, 0), (2023, 0, 0, 1), (2023, 0, 1, 1)]
    if job[1:] == (15, 0, 1):
        cases.extend((y, m, 0, 0) for y in range(2023, 2026) for m in range(12))
    return [test(job, c) for c in cases]


def main(workers):
    t = time.monotonic()
    initialize()
    jobs = [(float(size), *s) for size in SPEC["规模"] for s in SPEC["环境"]]
    base = test(jobs[-1], (2023, 0, 0, 1))
    print("账户复算", base[1], time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        records = [r for group in pool.map(batch, jobs) for r in group]
    checks, names, times = ([q for r in records for q in r[j]] for j in (1, 2, 3))
    head = "规模 入场 高费 退出 "
    case = head + "开始年 开始月 递补 四年 "
    stats = "利润 时均 回撤 最差日 日损 开仓 手续费 资金费 开仓额 平仓额 暂停分钟 持仓分钟 退出笔数".split()
    outcome = (
        case
        + "首时 末时 小时 "
        + " ".join(arm + k for arm in ["原", "新"] for k in stats)
        + " 净增量 时均增量 改善 倒退 去一 去五 去十 优日 劣日"
    )
    cols = case + "试验 利润差 回撤差 最差额差 开仓差 手续费差 资金费差"
    asset = head + "递补 年 月 合约 原净 新净 增量 原成交额 新成交额 原手续费 新手续费 新增 取消 改变"
    event = head + "时刻 依据净额 调整 原净开仓 新净开仓 原收益 新收益 差额"
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}
    for k, fields, values in [
        ("accounts", outcome, [r[0] for r in records]),
        ("assets", asset, names),
        ("changes", event, times),
        ("checks", cols, checks),
    ]:
        assert all(len(r) == len(fields.split()) for r in values), k
        file = DEST / (k + ".csv")
        write_csv(file, fields.split(), values)
        files[file.name] = digest(file)
    f = DEST / "returns.npz"
    full = [r for r in records if r[4] is not None]
    np.savez_compressed(f, keys=np.array([r[0][:8] for r in full]), days=np.stack([r[4] for r in full]))
    files[f.name] = digest(f)
    frozen(
        DEST / "proof.json",
        dict(plan=KEY, source=digest(Path(__file__)), files=files, duration=time.monotonic() - t),
    )
    print("连续账户与起点", len(records), len(checks), len(names), len(times), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
