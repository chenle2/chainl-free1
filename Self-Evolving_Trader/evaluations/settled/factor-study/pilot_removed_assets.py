from __future__ import annotations
import time
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from pilot_sequence import prepare, DATA, QUEUE, SCALE, BASE, portion, settings, run, DEST as PRIOR
from pressure_audit import HOME, tab
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv

DEST = HOME / "drop-assets-127"
PLAN = DEST.with_suffix(".json")
KEY = "ee1137680e11be64c27e8131abba594b307cd406b418c7fa95f6ba80ce1cca1a"
SPEC = read(PLAN)["design"]
TARGET = {}
EXCLUDE = {}
MASK = {}


def selection():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    prior = read(PRIOR / "proof.json")
    assert all(digest(PRIOR / f) == v for f, v in prior["files"].items())
    df = tab(PRIOR / "assets.csv")
    active = df[(df.年 > 2022) & (df.递补 == 0) & (df.顺序 == 1) & (df.标记门槛 == 1)]
    results = active[
        ((active.方式 == 0) & (active.约束 == 0)) | ((active.方式 == 2) & (active.名义倍数 == 2))
    ].pivot_table(index="合约", columns="名义倍数", values="净收益", aggfunc="sum", fill_value=0.0)
    strong = results[2.0].sort_values(ascending=False)
    small = results[1.0].sort_values(ascending=False)
    added = (strong - small).sort_values(ascending=False)
    assert abs(strong.sum() - 50.97881) < 1.0e-4 and abs(small.sum() - 37.15961) < 1.0e-4
    panels = [
        [],
        strong.index[:1],
        strong.index[:3],
        strong.index[:5],
        added.index[:3],
        strong.index[-1:],
        SPEC["离线名单"],
        small.index[:3],
        set(small.index[:3]) | set(strong.index[:3]),
    ]
    for j, seq in enumerate(panels):
        EXCLUDE[j] = sorted(seq)
    for r in tab(PRIOR / "profiles.csv").itertuples():
        if r.顺序 == 1 and r.标记门槛:
            TARGET[r.方式, r.名义倍数, r.约束, r.进场分钟, r.高费用, r.退出等待, r.起始年, r.递补] = np.array(
                [r.净收益, r.回撤, r.最大日损, r.开仓, r.停机, r.手续费, r.资金费, r.风险拒绝]
            )
    prepare()
    for k, source in DATA.items():
        for j, symbols in EXCLUDE.items():
            mask = np.zeros((len(source.clock), 20), dtype=np.bool_)
            for a, b in source.spans:
                mask[a:b] = np.isin(source.symbols[a], symbols)
            MASK[k, j] = mask


def replay(key, job, state, section):
    mode, mult, guard, delay, cost, wait = job
    cfg = settings((2, 24, delay, cost, wait))
    original = list(portion(key, 0, 12))
    cut = MASK[key, section]
    original[6] = np.where(cut, 0.0, original[6])
    levels = np.zeros(20)
    levels[0] = 100.0
    levels[10:15] = BASE["缓冲"]
    diag = np.zeros(15)
    result = run(
        *original,
        cfg,
        *state,
        True,
        1.0,
        float(mult),
        levels,
        True,
        mode,
        guard,
        diag,
        QUEUE[key][1],
        True,
        False,
        SCALE[key],
    )
    status, t, cash, pnl, info, nav, counts, events = result
    if status:
        raise RuntimeError((key, job, section, t, status))
    assert np.nanmin(nav) > 0.0 and levels[18] == 0.0 and (not guard or not diag[8])
    assert abs(info[-1, 13] - cash) < 1.0e-7 and abs(cash - state[0] - pnl.sum()) < 1.0e-6
    np.testing.assert_allclose(pnl.sum(1), info[:, 1] - info[:, 0], atol=1.0e-6, rtol=0.0)
    assert np.all(pnl[cut] == 0.0) and abs(events[:, 5].sum() - info[:, 2].sum()) < 1.0e-6
    trades = np.zeros_like(pnl)
    for e in events[events[:, 2] == 0]:
        h = (int(e[0]) - int(original[0][0])) // 3600
        j = int(e[1])
        assert not cut[h, j]
        trades[h, j] = e[3] * e[4]
    assert abs(abs(trades).sum() - info[:, 4].sum()) < 1.0e-6
    next_state = (cash, int(info[-1, 14]), info[-1, 15], bool(info[-1, 10]))
    stats = [
        info[:, 9].max(),
        info[:, 7].sum(),
        counts[16],
        info[:, 2].sum(),
        info[:, 3].sum(),
        diag[2],
        counts[6],
        diag[5],
        diag[8],
        diag[9],
        levels[18],
        levels[0],
    ]
    return next_state, pnl, nav, trades, stats


def trial(job):
    reports = []
    checkpoints = []
    months = []
    series = []
    controls = {}
    prior = None
    for section in EXCLUDE:
        for y, o in [(2022, 0), (2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1)]:
            key = (y, o)
            if y <= 2023:
                state = (80.0, -1, 80.0, False)
                curves = [np.array([80.0])]
                stats = []
                days = []
                changes = []
            if y == 2026 and o:
                assert prior is not None
                state, curves, stats, days, changes = prior
            if y == 2026 and not o:
                prior = (state, list(curves), list(stats), list(days), list(changes))
            state, pnl, curve, opens, part = replay(key, job, state, section)
            if section == 0:
                controls[key] = (pnl, opens)
            base, old = controls[key]
            excluded = MASK[key, section]
            removed = np.where(excluded, base, 0.0)
            rest = base - removed
            alternative = pnl - rest
            added = (opens != 0.0) & (old == 0.0)
            lost = (opens == 0.0) & (old != 0.0)
            resized = (opens != 0.0) & (old != 0.0) & (abs(opens - old) > 1.0e-7)
            for mi, (a, b) in enumerate(DATA[key].spans):
                cols = slice(a, b)
                months.append(
                    [
                        *job,
                        section,
                        y,
                        o,
                        mi + 1,
                        pnl[cols].sum(),
                        base[cols].sum(),
                        removed[cols].sum(),
                        alternative[cols].sum(),
                        int(added[cols].sum()),
                        int(lost[cols].sum()),
                        int(resized[cols].sum()),
                        abs(opens[cols]).sum(),
                        abs(old[cols]).sum(),
                    ]
                )
            changes.append(
                [base.sum(), removed.sum(), alternative.sum(), added.sum(), lost.sum(), resized.sum()]
            )
            curves.append(curve)
            days.append(pnl.sum(1).reshape(-1, 24).sum(1))
            stats.append(part)
            if y not in (2022, 2026):
                continue
            year = 2022 if y == 2022 else 2023
            row = [*job, section, year, o]
            values = np.concatenate(curves)
            daily = np.concatenate(days)
            hours = len(daily) * 24
            assert len(values) == hours * 60 + 1 and abs(daily.sum() + 80.0 - state[0]) < 1.0e-6
            total = state[0] - 80.0
            draw = 100.0 * np.nanmax(1.0 - values / np.fmax.accumulate(values))
            worst = 100.0 * np.nanmin(values[1440:] / values[:-1440] - 1.0)
            aggregate = np.array(stats).sum(0)
            for j in [0, 9]:
                aggregate[j] = np.array(stats)[:, j].max()
            aggregate[11] = np.array(stats)[:, 11].min()
            comparison = np.sum(changes, axis=0)
            assert abs(total - (comparison[0] - comparison[1] + comparison[2])) < 1.0e-6
            if section == 0:
                delta = np.subtract([total, draw, *aggregate[:6]], TARGET[(*job, year, o)])
                assert abs(delta).max() < 1.0e-6
                checkpoints.append([*row, *delta])
            reports.append(
                [
                    *row,
                    hours,
                    total,
                    total / hours,
                    draw,
                    worst,
                    *aggregate,
                    *comparison,
                    total - np.sort(daily)[-10:].sum(),
                ]
            )
            if y == 2026:
                series.append(daily)
    return reports, checkpoints, months, np.stack(series)


def main(workers):
    t = time.monotonic()
    selection()
    jobs = [(mode, float(mult), guard, *env) for mode, mult, guard in SPEC["参数"] for env in SPEC["环境"]]
    baseline = trial(jobs[0])
    print("复核基准", baseline[1][0], time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        out = [baseline, *pool.map(trial, jobs[1:])]
    summary, checks, monthly = ([r for group in out for r in group[k]] for k in range(3))
    base = "方式 名义倍数 约束 进场分钟 高费用 退出等待 剔除 "
    header = base + "起始年 递补 "
    detail = (
        header
        + "小时 净收益 每小时 回撤 最差日 最大日损 开仓 停机 手续费 资金费 风险拒绝 缺失分钟 开仓额 超额开仓 预计损失 穿透 最低余量 原版净额 直接剔除贡献 机会变化 新增 短缺 调量 去十日"
    )
    check = header + "收益差 回撤差 日损差 开仓差 停机差 手续差 资金差 拦截差"
    monthly_cols = (
        base + "年 递补 月 净收益 原版净额 直接剔除贡献 机会变化 新增 短缺 调量 当前开仓额 原版开仓额"
    )
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}
    for label, cols, table in [
        ("profiles", detail, summary),
        ("checks", check, checks),
        ("monthly", monthly_cols, monthly),
    ]:
        assert all(len(v) == len(cols.split()) for v in table), label
        file = DEST / (label + ".csv")
        write_csv(file, cols.split(), table)
        files[file.name] = digest(file)
    daily = DEST / "daily.npz"
    np.savez_compressed(daily, settings=np.array(jobs), profit=np.stack([x[3] for x in out]))
    files[daily.name] = digest(daily)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            excluded=EXCLUDE,
            files=files,
            duration=time.monotonic() - t,
        ),
    )
    print("市场覆盖对照", len(summary), len(checks), len(monthly), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
