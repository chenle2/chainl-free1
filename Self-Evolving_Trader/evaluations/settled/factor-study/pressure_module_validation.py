from __future__ import annotations
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from entry_filter import candidate
from exit_capacity import estimate_capacity, exit_rule, exit_targets
from pressure_audit import HOME, CASES, tab
from pressure_inputs import load_data
from pressure_spreads import tables
from pressure_impact import ORIGINAL, verify, DIR as MEASURE
from pressure_engine import assigned
from pressure_liquid_engine import run_year
from pressure_minute_prices import OUTPUT
from position_overlay import PositionInputs
from entry_filter import FlowHistory, select_month

DATA = {}
EXPECTED = {}
DEST = HOME / "policy-check"


def prepare(key):
    src = load_data(*key, True)
    spot = tables(src)[2]
    params = candidate()
    w = []
    for i, (left, right) in enumerate(src.spans):
        n = right - left
        ticks = src.clock[left:right]
        axis = np.arange(ticks[0] - 960 * 3600, ticks[-1] - 3600, 3600)
        series = src.series[i]
        log = series[958 : 958 + n]
        hours = series[790 : 958 + n]
        cash = spot[i, : 168 + n]
        adapted = PositionInputs(
            ticks,
            src.targets[left:right, 0],
            axis,
            series[: 958 + n, :, 3],
            series[: 958 + n, :, 8] > 0,
            log[:, :, 12],
            log[:, :, 11],
            log[:, :, 13],
        )
        volumes = FlowHistory(axis[-n - 168 :], hours[:, :, 4], hours[:, :, 5], cash[:, :, 4], cash[:, :, 5])
        w.append(select_month(adapted, volumes, params).targets)
    file = OUTPUT / f"{key[0]}-{key[1]}.npy"
    assert digest(file) == read(OUTPUT / "register.json")["files"][file.name]
    DATA[key] = src, np.vstack(w), np.load(file, mmap_mode="r", allow_pickle=False)


def sample(job):
    y, o, lag, portion = job
    src, _, feed = DATA[y, o]
    values = ORIGINAL[y, o, lag, portion][7]
    policy = exit_rule(lag, portion)
    errors = []
    for i, (a, b) in enumerate(src.spans):
        for remain in [168, 72, 48, 24, 12, 6, 3, 1]:
            t = b - remain
            raw = feed[t - 169 : t - 1, :, :, 1:3].reshape(-1, 20, 2)
            when = int(src.clock[t])
            times = np.arange(when - 169 * 3600, when - 3600, 60)
            depth = estimate_capacity(times, raw, when, src.lot[i, 0], policy)
            errors.append(abs(depth - values[t]).max())
            np.testing.assert_allclose(depth, values[t], rtol=1.0e-13, atol=1.0e-8)
    return [*job, len(errors), max(errors)]


def run(job):
    y, o, phase, lag, portion, flag = job
    src, w, feed = DATA[y, o]
    current, final, trades = EXPECTED[job]
    schedule = exit_rule(lag, portion)
    params = candidate()
    inputs = [current, 10000.0, flag, 7.5, 2.0, 4.0, portion, params.turnover_threshold]
    curves = ORIGINAL[y, o, lag, portion][7]
    on = np.arange(len(src.clock)) % 6 == phase
    stats, net, _, log = run_year(src, w, on, lag, inputs, True, 1, 2, curves)
    nav = current + np.r_[0.0, net.cumsum()]
    assert abs(nav[-1] - final) < 1.0e-5 and trades == stats[10]
    error = 0.0
    count = 0
    total = 0
    for i, (a, b) in enumerate(src.spans):
        locked = np.zeros(20, dtype=bool)
        for t in range(b - 168, b):
            original = log[t - 1, :, 1]
            goal = np.empty(20, dtype=float)
            scale = 0.98 * (nav[t] if flag else min(nav[t], 10000.0))
            tape = src.hour[t]
            gross = np.sum(abs(original * tape[:, 6]))
            assigned(
                tape,
                original,
                scale,
                w[t],
                src.lot[i, 0],
                src.lot[i, 1],
                src.lot[i, 2],
                params.turnover_threshold,
                goal,
                bool(on[t]) or gross > nav[t],
                bool(on[t]),
                gross,
            )
            result = exit_targets(
                int(src.clock[t]),
                int(src.clock[b - 1]) + 3600,
                original,
                goal,
                locked,
                src.lot[i, 0],
                src.lot[i, 1],
                curves[t],
                schedule,
            )
            locked = result.restricted
            total += int(result.newly_restricted.sum())
            count += 1
            mismatch = abs(result.target - log[t, :, 0]).max()
            if mismatch > 1.0e-6:
                raise ValueError((job, i, t, mismatch))
            error = max(error, mismatch)
    return [*job, len(net), int(trades), count, total, error, abs(nav[-1] - final)]


def main():
    before = time.time()
    verify()
    known = tab(MEASURE / "annual.csv")
    idx = (
        (known.策略 == 41)
        & (known.退出 == 19)
        & (known.连续 == 1)
        & (known.费用 == "压力")
        & (known.仓位上限 == 10000)
    )
    for row in known[idx].itertuples():
        entry = row.年, row.递补, row.起点, row.延迟, row.参与率, row.复投
        EXPECTED[entry] = row.起始权益, row.结束权益, row.成交数
    assert len(EXPECTED) == 480
    for k in CASES:
        prepare(k)
    check = sorted(set((x[0], x[1], x[3], x[4]) for x in EXPECTED))
    depths = []
    results = []
    with ProcessPoolExecutor(max_workers=18, mp_context=get_context("fork")) as pool:
        for future in as_completed([pool.submit(sample, q) for q in check]):
            depths.append(future.result())
        for future in as_completed([pool.submit(run, k) for k in EXPECTED]):
            results.append(future.result())
            if len(results) % 48 == 0:
                print(len(results), time.time() - before, flush=True)
    DEST.mkdir(exist_ok=True, parents=True)
    records = {}
    for title, fields, items in [
        ("estimates", "年 递补 延迟 参与率 检验数 最大误差", depths),
        (
            "policies",
            "年 递补 起点 延迟 参与率 复投 小时 成交数 逐时检查数 限流次数 目标数量误差 收益差",
            results,
        ),
    ]:
        f = DEST / (title + ".csv")
        write_csv(f, fields.split(), sorted(items))
        records[f.name] = digest(f)
    frozen(
        DEST / "proof.json",
        dict(
            script=digest(Path(__file__)),
            code={
                s: digest(Path(__file__).with_name(s))
                for s in ("exit_capacity.py", "entry_filter.py", "position_overlay.py")
            },
            reference=digest(MEASURE / "evidence.json"),
            profiles=len(results),
            files=records,
        ),
    )
    print(
        "执行核验",
        len(results),
        sum(row[6] for row in results),
        sum(row[8] for row in results),
        max(row[10] for row in results),
        max(row[11] for row in results),
    )


if __name__ == "__main__":
    main()
