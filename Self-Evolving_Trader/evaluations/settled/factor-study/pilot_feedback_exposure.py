from __future__ import annotations
from pathlib import Path
import time
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from pilot_real_costs import initialize, MEASURES, DEST as LAST
from pilot_exposure_context import BASE, settings, portion, MASK, QUEUE, run
from feedback_market_sources import DEST as LEDGER

OUTPUT = HOME / "lagged-feedback-134"
PLAN = OUTPUT.with_suffix(".json")
KEY = "d1be94a7b7963520597393ba4c3a6158a3d359fe84c444cb3d975e47d82c9355"
SPEC = read(PLAN)["design"]
STORED = {}


def previous():
    overview = read(LEDGER / "trial-1315/results/proof.json")
    file = LEDGER / "trial-1315/results/prior.csv"
    assert overview["files"]["prior.csv"] == digest(file)
    d = tab(file)
    assert (d.依据结束 < d.开始).all()
    rows = []
    for (interval, n), s in d.groupby([d.结束 - d.开始, d.回看小时]):
        group = s[s.拟暂停 == 1].drop_duplicates(["开始", "既有净额", "随后净额", "既有成本"])
        if not len(group):
            continue
        denom = 80.0 if interval == 900 else 10000.0
        diff = group.未计换仓差 / denom * 10000.0
        neutral = group.assign(diff=diff).groupby(["开始", "来源"])["diff"].mean().groupby(level=0).mean()
        rows.append(
            [interval, n, len(group), len(neutral), neutral.mean(), neutral.median(), int(sum(neutral > 0))]
        )
    return rows


def setup():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    initialize()
    assert read(LAST / "proof.json")["files"]["profiles.csv"] == digest(LAST / "profiles.csv")
    for r in tab(LAST / "profiles.csv").itertuples():
        if r.费用标志 == -1 or r.规则 or r.参与 != 0.01:
            continue
        if (r.入场, r.止损等待, r.追加成本, r.费用标志) not in (
            (15, 1, 0.0, 0.0),
            (15, 3, 8.0, 7.5),
            (18, 3, 8.0, 7.5),
        ):
            continue
        STORED[r.上限, r.剔除, r.入场, int(r.费用标志 > 0), r.止损等待, r.起始年, r.递补] = (
            r.净收益,
            r.回撤,
            r.最大日损,
            r.开仓,
            r.停机,
            r.手续费,
            r.资金费,
        )


def scale_of(size, mode, n, lifetime, prior):
    if mode == 0:
        return np.ones(lifetime)
    assert n in SPEC["时窗"]
    pnl = np.r_[prior[0], prior[1]]
    window = np.lib.stride_tricks.sliding_window_view(pnl, n)
    ids = len(prior[0]) + np.arange(lifetime) - 1 - n
    eligible = ids >= 0
    totals = window[np.maximum(0, ids)].sum(1)
    action = totals <= 0.0 if mode in (1, 3) else totals > 0.0
    reduced = 1.0 / size if mode <= 2 else 0.0
    return np.where(eligible, np.where(action, reduced, 1.0), 1.0 / size)


def season(key, params, state, mode, n, series):
    size, removed, entry, cost, delay = params
    cfg = settings((2, 24, entry, cost, delay))
    cfg[3] = 7.5 if cost else MEASURES["commission"]
    cfg[4] = MEASURES["increment"] + (8.0 if cost else 0.0)
    args = list(portion(key, 0, 12))
    mask = MASK[key, removed]
    args[6] = np.where(mask, 0.0, args[6])
    capital = np.zeros(20)
    capital[0] = 100.0
    capital[10:15] = BASE["缓冲"]
    check = np.zeros(15)
    h = len(args[0])
    factors = scale_of(size, mode, n, h, series)
    adjustment = np.broadcast_to(factors[:, None], (h, 20)).copy()
    status, offset, last, pnl, info, nav, counts, events = run(
        *args, cfg, *state, True, 1.0, size, capital, True, 2, 1, check, QUEUE[key][1], 1, False, adjustment
    )
    if status:
        raise RuntimeError((params, key, mode, n, status, offset))
    hour = pnl.sum(1)
    assert (
        abs(last - state[0] - hour.sum()) < 1.0e-6
        and not check[8]
        and not capital[18]
        and not pnl[mask].any()
    )
    np.testing.assert_allclose(hour, info[:, 1] - info[:, 0], atol=1.0e-6, rtol=0.0)
    orders = np.zeros_like(pnl)
    for e in events[events[:, 2] == 0.0]:
        j = (int(e[0]) - int(args[0][0])) // 3600
        orders[j, int(e[1])] = e[3] * e[4]
    assert not orders[factors == 0.0].any() and abs(abs(orders).sum() - info[:, 4].sum()) < 1.0e-6
    return (
        (last, int(info[-1, 14]), info[-1, 15], bool(info[-1, 10])),
        nav,
        hour,
        orders,
        [
            info[:, 9].max(),
            info[:, 7].sum(),
            counts[16],
            info[:, 2].sum(),
            info[:, 3].sum(),
            info[:, 4].sum(),
            info[:, 5].sum(),
            int((factors < 1).sum()),
            counts[10],
            counts[6],
        ],
    )


def evaluate(params, rule, reference):
    size, section, entry, cost, wait = params
    mode, n = rule
    accum = []
    checks = []
    daily = []
    old = None
    for y, o in ((2022, 0), (2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1)):
        k = y, o
        if y <= 2023:
            state = (80.0, -1, 80.0, False)
            tape = [np.array([80.0])]
            days = []
            stats = []
            changes = []
        if o:
            assert old
            state, tape, days, stats, changes = old
        if y == 2026 and not o:
            old = (state, list(tape), list(days), list(stats), list(changes))
        prior = reference[y - 1, 0][0][-25:] if mode != 0 and y > 2023 else np.zeros(0)
        state, nav, hour, fills, meta = season(
            k, params, state, mode, n, (prior, reference[k][0]) if mode else None
        )
        if mode == 0:
            reference[k] = hour, fills
        ref, start = reference[k]
        pnl = hour - ref
        changes.append(
            [
                int(((fills != 0.0) & (start == 0.0)).sum()),
                int(((fills == 0.0) & (start != 0.0)).sum()),
                int(((abs(fills - start) > 1.0e-7) & (start != 0.0) & (fills != 0.0)).sum()),
                np.maximum(pnl, 0.0).sum(),
                np.minimum(pnl, 0.0).sum(),
                ref.sum(),
            ]
        )
        stats.append(meta)
        tape.append(nav)
        days.append(hour.reshape(-1, 24).sum(1))
        if y not in (2022, 2026):
            continue
        year = 2022 if y == 2022 else 2023
        head = [*params, *rule, year, o]
        curve = np.concatenate(tape)
        profit = np.concatenate(days)
        duration = 24 * len(profit)
        gain = state[0] - 80.0
        assert abs(gain - profit.sum()) < 1.0e-6
        dd = 100.0 * np.nanmax(1.0 - curve / np.fmax.accumulate(curve))
        worst = 100.0 * np.nanmin(curve[1440:] / curve[:-1440] - 1.0)
        total = np.asarray(stats).sum(0)
        total[0] = np.array(stats)[:, 0].max()
        contrast = np.asarray(changes).sum(0)
        net = gain - contrast[-1]
        if mode == 0:
            diff = np.subtract([gain, dd, *total[:5]], STORED[(*params, year, o)])
            assert np.max(abs(diff)) < 1.0e-6
            checks.append([*head, *diff])
        assert abs(net - contrast[3] - contrast[4]) < 1.0e-6
        accum.append(
            [
                *head,
                duration,
                gain,
                gain / duration,
                dd,
                worst,
                *total,
                *contrast,
                net,
                net / duration,
                gain - np.sort(profit)[-10:].sum(),
            ]
        )
        if y == 2026:
            daily.append(profit)
    return accum, checks, np.stack(daily)


def trial(job):
    refs = {}
    keys = [(0, 0)] + [(m, n) for m in range(1, 5) for n in SPEC["时窗"]]
    return [evaluate(job, k, refs) for k in keys]


def main(n):
    t = time.monotonic()
    priors = previous()
    setup()
    jobs = [
        (float(size), drop, *env) for size in SPEC["上限"] for drop in SPEC["剔除"] for env in SPEC["环境"]
    ]
    evaluate(jobs[0], (0, 0), {})
    output = {}
    print("模拟账本对照", len(jobs), priors, time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        active = {pool.submit(trial, k): k for k in jobs}
        for future in as_completed(active):
            output[active[future]] = future.result()
    profiles, checks = ([row for j in jobs for seq in output[j] for row in seq[m]] for m in (0, 1))
    head = "上限 剔除 入场 高费 等待 动作 窗口 起始年 递补 "
    cols = (
        head
        + "小时 净收益 每小时 回撤 最差日 日损 开仓 停机 手续费 资金费 开仓额 平仓额 触发小时 止损 缺失分钟 新增 减少 调量 改善 恶化 基准 净增量 每小时增量 去十日"
    )
    audit = head + "收益差 回撤差 日损差 开仓差 停机差 手续差 资金差"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, fields, values in [
        ("profiles", cols, profiles),
        ("checks", audit, checks),
        ("simulation", "间隔秒 回看 去重数 有效时间 均值 中位数 正期", priors),
    ]:
        assert all(len(v) == len(fields.split()) for v in values), name
        f = OUTPUT / (name + ".csv")
        write_csv(f, fields.split(), values)
        files[f.name] = digest(f)
    f = OUTPUT / "traces.npz"
    np.savez_compressed(f, days=np.stack([seq[2] for j in jobs for seq in output[j]]))
    files[f.name] = digest(f)
    frozen(
        OUTPUT / "proof.json",
        dict(
            plan=KEY,
            code=digest(Path(__file__)),
            ledger=digest(LEDGER / "trial-1315/results/proof.json"),
            files=files,
            elapsed=time.monotonic() - t,
        ),
    )
    print("反馈仓位", len(profiles), len(checks), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
