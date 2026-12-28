from __future__ import annotations
import time
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from pilot_removed_assets import selection, MASK, DEST as PRIOR
from pilot_sequence import DATA, QUEUE, BASE, portion, settings, run
from pilot_entry_context import observe, multiplier, EntryContext
from pressure_audit import HOME, tab
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv

DEST = HOME / "exposure-context-128"
PLAN = DEST.with_suffix(".json")
KEY = "8fae2968f2d59aadd1fdfde60f51d85ce711f80903dcec2ff4b835d1ea901421"
SPEC = read(PLAN)["design"]
F = {}
EXACT = {}


def context(key, length):
    args = portion(key, 0, 12)
    tape, demand = args[4], args[6]
    rows = len(demand)
    ready = np.zeros((rows, 20), bool)
    risk = np.zeros((len(SPEC["特征"]), rows, 20), bool)
    for a, b in DATA[key].spans:
        price = tape[a:b, -1, :, 0]
        volume = tape[a:b, :, :, 3:5].sum(1)
        values = observe(price, volume[:, :, 0], volume[:, :, 1], demand[a:b], length, SPEC["阈值"])
        indices = (25, 82, int((b - a) // 2), int(b - a - 1))
        for i in indices:
            window = price[i - 25 : i]
            seen = volume[i - 25 : i]
            if (
                np.isfinite(window).all()
                and np.all(window > 0.0)
                and np.isfinite(seen).all()
                and values.ready[i].all()
            ):
                sigma = np.sqrt((np.diff(np.log(window), axis=0) ** 2).mean(axis=0))
                s = np.sign(demand[a + i])
                ratio = np.log(window[-1] / window[-1 - length]) / (sigma * np.sqrt(length))
                flag = (np.median(ratio) * s < -0.5) & ((seen[-1, :, 1] - seen[-1, :, 0]) * s < 0.0)
                np.testing.assert_array_equal(flag, values.risk[1, i])
        ready[a:b] = values.ready
        risk[:, a:b] = values.risk
    return EntryContext(ready, risk)


def setup():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == h for k, h in read(PLAN)["inputs"].items())
    selection()
    assert digest(PRIOR / "profiles.csv") == read(PRIOR / "proof.json")["files"]["profiles.csv"]
    for r in tab(PRIOR / "profiles.csv").itertuples():
        if r.约束 == 1 and r.方式 in (0, 2):
            EXACT[r.名义倍数, r.剔除, r.进场分钟, r.高费用, r.退出等待, r.起始年, r.递补] = np.array(
                [r.净收益, r.回撤, r.最大日损, r.开仓, r.停机, r.手续费, r.资金费, r.风险拒绝]
            )
    for key in DATA:
        for n in SPEC["变动"]:
            F[key, n] = context(key, n)


def replay(key, job, state, section):
    length, condition, inverse, mult, delay, cost, wait = job
    mode = 0 if mult == 1.0 else 2
    cfg = settings((2, 24, delay, cost, wait))
    args = list(portion(key, 0, 12))
    cut = MASK[key, section]
    args[6] = np.where(cut, 0.0, args[6])
    levels = np.zeros(20)
    levels[0] = 100.0
    levels[10:15] = BASE["缓冲"]
    diag = np.zeros(15)
    adjust = multiplier(F[key, length], condition, inverse) if condition else np.ones_like(args[6])
    status, t, cash, pnl, info, nav, counts, events = run(
        *args, cfg, *state, True, 1.0, mult, levels, True, mode, 1, diag, QUEUE[key][1], 1, False, adjust
    )
    if status:
        raise RuntimeError((key, job, section, t, status))
    assert np.nanmin(nav) > 0.0 and levels[18] == 0.0 and not diag[8]
    assert abs(info[-1, 13] - cash) < 1.0e-7 and abs(cash - state[0] - pnl.sum()) < 1.0e-6
    np.testing.assert_allclose(pnl.sum(1), info[:, 1] - info[:, 0], atol=1.0e-6, rtol=0.0)
    assert np.all(pnl[cut] == 0.0) and abs(events[:, 5].sum() - info[:, 2].sum()) < 1.0e-6
    opens = events[events[:, 2] == 0.0]
    ids = ((opens[:, 0] - args[0][0]) // 3600).astype(int)
    active = adjust[ids, opens[:, 1].astype(int)] < 1.0
    assert abs(abs(opens[:, 3] * opens[:, 4]).sum() - info[:, 4].sum()) < 1.0e-6
    new = (cash, int(info[-1, 14]), float(info[-1, 15]), bool(info[-1, 10]))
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
        active.sum(),
        counts[10],
        float(info[:, 11].sum()),
    ]
    return new, pnl, nav, stats, opens


def trial(task):
    job, section = task
    length, feature, inverse, mult, delay, cost, wait = job
    reports = []
    checkpoints = []
    series = []
    history = []
    prior = None
    for y, o in ((2022, 0), (2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1)):
        key = y, o
        if y <= 2023:
            state = (80.0, -1, 80.0, False)
            curves = [np.array([80.0])]
            stats = []
            days = []
        if y == 2026 and o:
            assert prior is not None
            state, curves, stats, days = prior
        if y == 2026 and not o:
            prior = (state, list(curves), list(stats), list(days))
        state, pnl, curve, part, opens = replay(key, job, state, section)
        if section == 0 and cost == 0 and o == 0:
            for e in opens:
                h = (int(e[0]) - int(DATA[key].clock[0])) // 3600
                history.append([*job, y, int(e[0]), DATA[key].symbols[h, int(e[1])], e[3], e[4], e[5]])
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
        if feature == 0:
            delta = np.subtract(
                [total, draw, *aggregate[:6]], EXACT[mult, section, delay, cost, wait, year, o]
            )
            assert abs(delta).max() < 1.0e-6
            checkpoints.append([*row, *delta])
        reports.append(
            [*row, hours, total, total / hours, draw, worst, *aggregate, total - np.sort(daily)[-10:].sum()]
        )
        if y == 2026:
            series.append(daily)
    return reports, checkpoints, history, np.stack(series)


def main(workers):
    t = time.monotonic()
    setup()
    rules = [(0, 0, 0, float(size)) for size in SPEC["档位"]] + [
        (w, i, b, 2.0) for w in SPEC["变动"] for i in range(1, len(SPEC["特征"])) for b in (0, 1)
    ]
    tasks = [((*rule, *env), section) for rule in rules for section in SPEC["剔除"] for env in SPEC["环境"]]
    ref = trial(tasks[0])
    print("条件仓位", len(tasks), ref[1][0], time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        outcomes = [ref, *pool.map(trial, tasks[1:])]
    summary, checks, trades = ([r for group in outcomes for r in group[k]] for k in range(3))
    base = "窗口 规则 反向 上限 进场分钟 高费用 退出等待 "
    header = base + "剔除 起始年 递补 "
    detail = (
        header
        + "小时 净收益 每小时 回撤 最差日 最大日损 开仓 停机 手续费 资金费 风险拒绝 缺失分钟 开仓额 超额开仓 预计损失 穿透 缩减笔数 止损 持仓分钟 去十日"
    )
    check = header + "收益差 回撤差 日损差 开仓差 停机差 手续差 资金差 拦截差"
    tcols = base + "年 时刻 合约 数量 价格 费用"
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}
    for label, cols, table in [
        ("profiles", detail, summary),
        ("checks", check, checks),
        ("trades", tcols, trades),
    ]:
        assert all(len(v) == len(cols.split()) for v in table), label
        file = DEST / (label + ".csv")
        write_csv(file, cols.split(), table)
        files[file.name] = digest(file)
    daily = DEST / "daily.npz"
    np.savez_compressed(
        daily, settings=np.array([[*j, s] for j, s in tasks]), profit=np.stack([x[3] for x in outcomes])
    )
    files[daily.name] = digest(daily)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            rules=digest(Path(__file__).with_name("pilot_entry_context.py")),
            files=files,
            duration=time.monotonic() - t,
        ),
    )
    print("验证结果", len(summary), len(checks), len(trades), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
