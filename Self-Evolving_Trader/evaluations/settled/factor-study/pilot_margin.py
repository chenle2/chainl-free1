from __future__ import annotations
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import time
import numpy as np
from pressure_audit import HOME, tab
from pressure_shock_orders import STORAGE, WEIGHTS, PRICES, FEED
from pressure_prepared import view_at
from pilot_capped import prepare, ORDER, SPOT, settings, DEST as CONTROL
from pilot_leverage_engine import run
from pilot_recent_mark import ROOT as RECENT, NAMES, BEGIN
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv

DEST = HOME / "margin-stress-115"
PLAN = DEST.with_suffix(".json")
KEY = "283600b7794664f7e34a6441fad4da43f4b17dfc4dc111bc6dbee3475d3f517e"
SPEC = read(PLAN)["design"]
LATEST = {}
FIXED = {}


def setup():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    prepare()
    records = read(CONTROL / "proof.json")
    assert digest(CONTROL / "profiles.csv") == records["files"]["profiles.csv"]
    for r in tab(CONTROL / "profiles.csv").itertuples():
        if r.方式 == 2:
            FIXED[r.进场分钟, r.高费用, r.退出等待, r.递补] = r
    config = RECENT / "context.npz"
    assert digest(config) == read(RECENT / "proof.json")["files"][config.name]
    with np.load(config, allow_pickle=False) as z:
        LATEST.update({k: z[k] for k in z.files})
    assert digest(RECENT / "reference.npz") == read(RECENT / "source.json")["file"]
    with np.load(RECENT / "reference.npz", allow_pickle=False) as z:
        LATEST["marks"] = z["marks"]


def simulate(current, job, initial, day, reference, locked):
    multiple, margin, loss_factor, shift, cost, exit_delay = job
    options = settings((2, 24, shift, cost, exit_delay))
    options[7] = SPEC["日损"] * loss_factor
    levels = np.zeros(20)
    levels[0] = 100.0
    levels[10:15] = np.array(SPEC["缓冲"])
    full = current is not None
    if full:
        src = view_at(current, 0.0068 if current[0] == 2022 else 0.0)
        clock = src.clock
        symbols = src.symbols
        cols = (
            clock,
            src.spans,
            src.lot,
            src.hour,
            FEED[current],
            PRICES[current],
            WEIGHTS[current[0], current[1], 56][52],
            STORAGE[current][4][8],
            SPOT[current],
            ORDER[current],
        )
    else:
        n = len(LATEST["hour"])
        clock = BEGIN + np.arange(n) * 3600
        symbols = np.tile(NAMES, (n, 1))
        span = np.full((12, 2), n, dtype=np.int64)
        span[0, 0] = 0
        lots = np.broadcast_to(LATEST["lot"], (12, 3, 20)).copy()
        ids = np.broadcast_to(np.argsort(NAMES), (12, 20)).copy()
        demand = LATEST["weights"][:n]
        cols = (
            clock,
            span,
            lots,
            LATEST["hour"],
            np.ascontiguousarray(LATEST["bars"][:, :, :, 3:]),
            LATEST["marks"],
            demand,
            LATEST["risk"],
            np.isfinite(demand),
            ids,
        )
    result = run(*cols, options, initial, day, reference, locked, False, margin, multiple, levels, full)
    error, t, final, price, info, nav, counts, _ = result
    if error:
        return None, [int(clock[t]), error, final]
    np.testing.assert_allclose(price.sum(1), info[:, 1] - info[:, 0], atol=1.0e-6, rtol=0.0)
    assert abs(final - initial - price.sum()) < 1.0e-6 and np.nanmin(nav) > 0.0
    j = int(levels[2])
    tick = max(0, (int(levels[1]) - int(clock[0])) // 3600)
    symbol = symbols[tick, j] if levels[1] else "无持仓"
    first = symbols[(int(levels[6]) - int(clock[0])) // 3600, int(levels[7])] if levels[6] else "未触发"
    curve = np.r_[initial, nav]
    dd = 100.0 * np.nanmax(1.0 - curve / np.fmax.accumulate(curve))
    worst = 100.0 * np.nanmin(curve[60:] / curve[:-60] - 1.0)
    loss = 100.0 * np.nanmin(curve[1440:] / curve[:-1440] - 1.0)
    chrono = (final, int(info[-1, 14]), float(info[-1, 15]), bool(info[-1, 10]))
    report = [
        len(clock),
        initial,
        final,
        (final - initial) / len(clock),
        dd,
        worst,
        loss,
        info[:, 9].max(),
        int(counts[16]),
        info[:, 2].sum(),
        info[:, 3].sum(),
        info[:, 7].sum(),
        counts[4],
        info[:, 8].max(),
        levels[8],
        levels[9],
        levels[0],
        int(levels[1]),
        symbol,
        levels[3],
        levels[4],
        int(levels[6]),
        first,
        levels[5],
        counts[6],
        *levels[15:],
    ]
    return (chrono, report, nav), None


def trial(job):
    initial = (80.0, -1, 80.0, False)
    old = initial
    segments = []
    labels = []
    summary = []
    fail = []
    checks = []
    for when in (None, (2022, 0), (2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1)):
        y, o = (0, 0) if when is None else when
        if y == 2026 and o:
            initial = old
        if y == 2026 and not o:
            old = initial
        r, error = simulate(when, job, *initial)
        if error:
            fail.append([*job, y, o, *error])
            break
        current, report, curve = r
        labels.append([*job, y, o, *report])
        if y < 2023:
            continue
        initial = current
        if y < 2026:
            segments.append(curve)
            continue
        full = np.concatenate([np.array([80.0]), *segments, curve])
        assert len(full) == 34896 * 60 + 1
        net = current[0] - 80.0
        risk = 100.0 * np.nanmax(1.0 - full / np.fmax.accumulate(full))
        horizon = 100.0 * np.nanmin(full[60:] / full[:-60] - 1.0)
        day = 100.0 * np.nanmin(full[1440:] / full[:-1440] - 1.0)
        accounts = [r[8:] for r in labels if 2023 <= r[6] < 2026 or (r[6] == 2026 and r[7] == o)]
        assert len(accounts) == 4
        gap = min(x[16] for x in accounts)
        summary.append(
            [
                *job,
                o,
                net,
                net / 34896.0,
                risk,
                horizon,
                day,
                max(x[7] for x in accounts),
                sum(x[8] for x in accounts),
                sum(x[9] for x in accounts),
                sum(x[10] for x in accounts),
                sum(x[11] for x in accounts),
                sum(x[12] for x in accounts),
                max(x[13] for x in accounts),
                max(x[14] for x in accounts),
                max(x[15] for x in accounts),
                gap,
                sum(x[23] for x in accounts),
                *[sum(x[j] for x in accounts) for j in range(25, 30)],
            ]
        )
        if job[0] == job[1] == job[2] == 1 and (job[3], job[4], job[5], o) in FIXED:
            ref = FIXED[job[3], job[4], job[5], o]
            delta = np.subtract(
                [net, risk, horizon, day], [ref.净收益, ref.分钟回撤, ref.最差小时, ref.最差滚动日]
            )
            checks.append([*job, o, *delta])
    return labels, summary, fail, checks


def main(n):
    started = time.time()
    setup()
    jobs = sorted(
        {
            (m, leverage, w, k, c, e)
            for m in SPEC["倍数"]
            for leverage in SPEC["逐仓"]
            for w in (1, m)
            for k in SPEC["进场"]
            for c in (0, 1)
            for e in SPEC["退出"]
        }
    )
    out = {jobs[0]: trial(jobs[0])}
    print("等效规模检查", len(jobs), out[jobs[0]][3], time.time() - started, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        active = {pool.submit(trial, job): job for job in jobs[1:]}
        for f in as_completed(active):
            out[active[f]] = f.result()
            if len(out) % 120 == 0:
                print(len(out), time.time() - started, flush=True)
    costs, summary, failures, checks = ([v for k in jobs for v in out[k][i]] for i in range(4))
    base = "名义倍数 逐仓倍数 日损倍数 进场分钟 高费用 退出等待 "
    stress = " 压力005 压力010 压力025 压力050 压力100"
    period = (
        base
        + "年 递补 小时 期初 期末 每小时 回撤 最差小时 最差日 最大日损 停机 手续费 资金费 开仓 额度限制 最高持仓 最高实际倍数 最高占用 最低剩余比例 时刻 合约 开仓价 标记价 首次风险 首次合约 缺失标记 缺失分钟"
        + stress
    )
    combined = (
        base
        + "递补 净收益 每小时 回撤 最差小时 最差日 最大日损 停机 手续费 资金费 开仓 额度限制 最高持仓 最高实际倍数 最高占用 最低剩余比例 缺失标记"
        + stress
    )
    files = {}
    DEST.mkdir(parents=True, exist_ok=True)
    for label, names, rows in [
        ("annual", period, costs),
        ("profiles", combined, summary),
        ("failed", base + "年 递补 时间 类型 权益", failures),
        ("checks", base + "递补 净收益差 回撤差 小时差 日差", checks),
    ]:
        assert all(len(r) == len(names.split()) for r in rows), label
        path = DEST / (label + ".csv")
        write_csv(path, names.split(), rows)
        files[path.name] = digest(path)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            engine=digest(Path(__file__).with_name("pilot_leverage_engine.py")),
            files=files,
            seconds=time.time() - started,
        ),
    )
    print("分档对照", len(costs), len(summary), len(failures), len(checks), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
