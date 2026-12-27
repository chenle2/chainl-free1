from __future__ import annotations
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import sys
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from pressure_prepared import STORAGE, view_at, RULES, MARKETS
from pressure_deadline_select import setup, DEST as BASE, STUDY as LIMIT
from pressure_net_orders import STUDY as METHODS, WEIGHTS
from pressure_matching_engine import simulate

PLAN = HOME / "paired-liquidity-78.json"
KEY = "bf50291d51c849efc64b18e5b4a38d6e83d742e1facd331ab9eb3ea1c7d128c7"
STUDY = read(PLAN)["design"]
DEST = HOME / "paired-liquidity-78"
VOLUME = {}
TRUTH = {}


def capacity(job):
    y, o, lag, share = job
    src = STORAGE[y, o][0]
    cap = np.zeros((len(src.clock), 20, 2))
    pos = lag // 60
    error = []
    for i, (a, b) in enumerate(src.spans):
        step = src.lot[i, 0]
        samples = src.minute[a : b - 2, :, pos : pos + 15, 1:3]
        slots = np.floor(samples * share / step[None, :, None, None] + 1.0e-9)
        amount = (slots * step[None, :, None, None]).sum(axis=2)
        cut = np.lib.stride_tricks.sliding_window_view(amount, 168, axis=0)
        moved = np.quantile(cut, 0.25, axis=-1)
        assert len(moved) == b - a - 169
        cap[a + 169 : b] = moved
        earlier = STORAGE[y, o][3][lag, share]
        np.testing.assert_allclose(cap[b - 168 : b], earlier[b - 168 : b], atol=1.0e-6, rtol=1.0e-12)
        for k in (a + 169, a + 307, b - 170, b - 1):
            source = src.minute[k - 169 : k - 1, :, pos : pos + 15, 1:3]
            qty = np.floor(source * share / step[None, :, None, None] + 1.0e-9) * step[None, :, None, None]
            independent = np.quantile(qty.sum(2), 0.25, axis=0)
            error.append(float(np.max(abs(independent - cap[k]))))
            np.testing.assert_allclose(independent, cap[k], atol=1.0e-7, rtol=1.0e-12)
    return job, cap, max(error)


def initialize(n):
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    setup()
    assert digest(BASE / "annual.csv") == read(BASE / "proof.json")["files"]["annual.csv"]
    previous = tab(BASE / "annual.csv")
    for r in previous[previous.方法 == 23].itertuples():
        TRUTH[r.方案, r.相位, r.延迟, r.复投, r.年, r.递补] = r.期初, r.期末, r.执行支出, r.资金费
    assert len(TRUTH) == 192
    jobs = [(*k, lag, rate) for k in MARKETS for lag in (180, 600) for rate in STUDY["参与率"]]
    verified = []
    with ProcessPoolExecutor(max_workers=min(12, n), mp_context=get_context("fork")) as pool:
        for key, values, error in pool.map(capacity, jobs):
            VOLUME[key] = values
            verified.append([*key, error])
    return verified


def trial(task):
    method, phase, lag, flag, part, fee, mode = task
    models = STUDY["模型"]
    pace, accel, window, condition, _ = LIMIT["参数"][23]
    control = {9: 9, 25: 9, 43: 11, 52: 13, 53: 14}[method]
    _, interval, turn, _, _ = METHODS["选项"][method]
    assert interval == METHODS["选项"][control][1] and turn == METHODS["选项"][control][2]
    safety = METHODS["预防"]
    _, kind, _, _, cap = RULES["规则"][safety]
    original = None
    value = 10000.0
    records = []
    traces = []
    four = []
    daily = []
    failures = []
    tests = []
    for y, o in MARKETS:
        if y == 2023:
            value = 10000.0
        if o:
            value = original
        elif y == 2026:
            original = value
        header = [*task, y, o]
        if value is None:
            failures.append([*header, "前期中断"])
            continue
        key = y, o
        data = view_at(key, 0.0068 if y == 2022 else 0.0)
        active = np.arange(len(data.clock)) % interval == phase
        target = WEIGHTS[y, o, models][method]
        old = WEIGHTS[y, o, models][control]
        depth = STORAGE[key][3][lag, part]
        guard = STORAGE[key][4][safety]
        units = VOLUME[y, o, lag, part]
        cfg = np.array([value, 10000.0, flag, *STUDY["费用"][fee], 4.0, part, turn])
        tally = np.zeros(5)
        raw = simulate(
            data.hour,
            data.minute,
            data.exit,
            data.lot,
            data.spans,
            target,
            active,
            lag // 60,
            cfg,
            False,
            window,
            pace,
            accel,
            condition,
            depth,
            guard,
            kind,
            cap,
            np.zeros(3),
            old,
            units,
            mode,
            tally,
        )
        status, t, j, net, exposure, _, stats, _ = raw
        if status:
            failures.append([*header, f"{data.clock[t]} {data.symbols[t, j]}"])
            value = None
            continue
        end = value + net.sum()
        if ((mode == 1) or (mode == 0 and method == 9)) and not fee and part == 0.01:
            expected = TRUTH[method, phase, lag, flag, y, o]
            check = abs(np.subtract([value, end, stats[1], stats[2]], expected))
            assert check.max() < 1.0e-5
            tests.append([*header, *check])
        nav = value + np.r_[0.0, net.cumsum()]
        draw = 100.0 * np.max(1.0 - nav / np.maximum.accumulate(nav))
        low = 100.0 * np.min(np.diff(nav) / nav[:-1])
        records.append(
            [
                *header,
                value,
                end,
                net.mean(),
                draw,
                low,
                exposure.mean(),
                stats[0],
                stats[1],
                stats[2],
                stats[4],
                stats[5],
                stats[6],
                *tally,
            ]
        )
        value = end
        if y == 2022:
            continue
        if y < 2026:
            traces.append(net)
            continue
        if len(traces) != 3:
            continue
        gain = np.concatenate([*traces, net])
        path = 10000.0 + np.r_[0.0, gain.cumsum()]
        assert abs(value - path[-1]) < 1.0e-5 and len(gain) == 34896
        days = gain.reshape(-1, 24).sum(1)
        dd = 100 * np.max(1.0 - path / np.maximum.accumulate(path))
        four.append(
            [
                *task,
                o,
                gain.mean(),
                gain.sum(),
                dd,
                100.0 * np.min(gain / path[:-1]),
                100.0 * np.min(days / path[:-1:24]),
                np.log(value / 10000.0) * 1.0e4 / len(gain),
            ]
        )
        daily.append(days)
    return records, four, failures, tests, daily


def main(n):
    started = time.time()
    verified = initialize(n)
    tasks = [
        (method, p, d, flag, portion, fee, mode)
        for method in STUDY["方案"]
        for p in range(METHODS["选项"][method][1])
        for d in (180, 600)
        for flag in (0, 1)
        for portion in STUDY["参与率"]
        for fee in (0, 1)
        for mode in range(6)
    ]
    results = {tasks[0]: trial(tasks[0])}
    print("容量检查", max(q[-1] for q in verified), time.time() - started, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        pending = {pool.submit(trial, job): job for job in tasks[1:]}
        for f in as_completed(pending):
            results[pending[f]] = f.result()
            if len(results) % 96 == 0:
                print(len(results), time.time() - started, flush=True)
    annual, profiles, bad, tests, daily = ([r for k in tasks for r in results[k][i]] for i in range(5))
    assert len(tests) == 240 and len(annual) + len(bad) == len(tasks) * 6 and len(profiles) == len(daily)
    prefix = "策略 起点 延迟 复投 参与率 高费 方案 "
    period = prefix + "年 递补 "
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}
    for stem, heads, rows in [
        (
            "annual",
            period
            + "期初 期末 每小时 回撤 最差小时 平均持仓 成交额 交易成本 资金费 部分 未成交 未成交额 调权检查时数 拟调仓金额 估算可调 目标变动 变化次数",
            annual,
        ),
        ("paths", prefix + "递补 每小时 净收益 回撤 最差小时 最差日 几何基点", profiles),
        ("invalid", period + "原因", bad),
        ("controls", period + "开盘差 期末差 支出差 资金费差", tests),
        ("proofs", "年 递补 延迟 参与率 最大差", verified),
    ]:
        path = DEST / (stem + ".csv")
        assert all(len(r) == len(heads.split()) for r in rows), stem
        write_csv(path, heads.split(), rows)
        files[path.name] = digest(path)
    path = DEST / "daily.npz"
    np.savez_compressed(path, days=np.stack(daily))
    files[path.name] = digest(path)
    frozen(
        DEST / "proof.json",
        dict(
            code=digest(Path(__file__)),
            engine=digest(Path(__file__).with_name("pressure_matching_engine.py")),
            plan=KEY,
            files=files,
            seconds=time.time() - started,
        ),
    )
    print("完成", len(annual), len(profiles), len(bad), len(tests), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
