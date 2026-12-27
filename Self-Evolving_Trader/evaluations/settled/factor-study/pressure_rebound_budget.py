from __future__ import annotations
import time
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from pressure_audit import HOME, CASES, tab
from pressure_earlier_history import (
    FEEDS,
    BANK,
    TRIAL,
    prepare as early,
    SCHEDULE,
    market,
    month_edges,
    START,
    END,
)
from pressure_shared_funds import signal, CACHED, ORIGINAL, verify
from pressure_bounded_engine import run_year, FailedFill

KEY = "c72b74349dfffa05598ca6f7fb4b1cfb456016767995dd7965f1520af5c34409"
PLAN = HOME / "tail-budget-51.json"
STUDY = read(PLAN)["design"]
DEST = HOME / "tail-budget-51"
GOALS = {}
DRAWDOWN = {}
REGISTRY = {}


def alarms(price, spans, count):
    days = {}
    costs = {}
    for hours in (6, 24, 72):
        shocks = []
        adverse = []
        for m, (a, b) in enumerate(spans):
            values = price[m]
            x = values[958 - hours : 958 + b - a]
            assert len(x) == hours + b - a and (x > 0.0).all()
            recent = np.lib.stride_tricks.sliding_window_view(x, hours + 1, axis=0)
            peak = recent.max(2)
            tail = recent[:, :, -1]
            np.testing.assert_array_equal(tail, values[958 : 958 + b - a])
            decline = 1.0 - tail / peak
            assert np.all((decline >= 0.0) & (decline <= 1.0))
            shocks.append(decline)
            adverse.append(peak - tail)
        days[hours] = np.vstack(shocks)
        costs[hours] = np.vstack(adverse)
    flags = np.stack(
        [np.where(days[h] >= threshold, costs[h], 0.0) for name, mode, h, threshold, portion in STUDY["规则"]]
    )
    assert flags.shape == (len(STUDY["规则"]), count, 20)
    return flags


def setup():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    verify()
    early()
    source = FEEDS[min(FEEDS)]
    dates = month_edges(START, END)
    past = [market(a, b)[0].panel.close for a, b in dates]
    DRAWDOWN[2022, 0] = alarms(past, source.spans, len(source.clock))
    for k in CASES:
        signal(k)
        h, values, _ = CACHED[k]
        DRAWDOWN[k] = alarms(h.series[:, :, :, 3], h.spans, len(h.clock))
        GOALS[k] = (h, {j: values[j] for j in STUDY["方案"]})
    base = HOME / "crash-49"
    assert digest(base / "annual.csv") == read(base / "proof.json")["files"]["annual.csv"]
    df = tab(base / "annual.csv")
    selection = df[df.措施.isin([0, 1]) & df.方案.isin(STUDY["方案"])]
    for r in selection.itertuples():
        REGISTRY[r.年, r.递补, r.方案, r.相位, r.延迟, r.复投, r.高成本, r.参与率, r.终止价, r.措施] = [
            r.期初,
            r.期末,
            r.成交数,
            r.交易成本,
            r.资金费,
        ]
    assert len(REGISTRY) == 1280
    print("基准核对", len(REGISTRY), flush=True)


def measure(task, year, other, valuation, cash, record):
    model, phase, delay, wealth, rate, costs, action = task
    step, turn = SCHEDULE[model]
    if year == 2022:
        source = FEEDS[valuation]
        target = TRIAL[0, model]
        depth = BANK[delay, rate]
    else:
        source, plans = GOALS[year, other]
        target = plans[model]
        depth = ORIGINAL[year, other, delay, rate][7]
    shock = DRAWDOWN[year, other][action]
    _, mode, _, _, maximum = STUDY["规则"][action]
    fees = STUDY["费用"][costs]
    values = [cash, 10000.0, wealth, *fees, 4.0, rate, turn]
    selected = np.arange(len(source.clock)) % step == phase
    return run_year(source, target, selected, delay, values, record, 1, 2, depth, shock, mode, maximum)


def trial(task):
    model, phase, delay, wealth, rate, costs, action = task
    errors = []
    failures = []
    annual = []
    curves = []
    paths = []
    boundary = min(FEEDS)
    early_values = sorted(FEEDS) if rate == 0.01 and costs == 0 else [boundary]
    seed = None
    capital = 10000.0
    for year, other, valuation in [(2022, 0, x) for x in early_values] + [(y, o, 0.0) for y, o in CASES]:
        if year == 2022:
            capital = 10000.0
        elif year == 2023:
            capital = 10000.0
        elif other:
            capital = seed
        elif year == 2026:
            seed = capital
        header = [*task, year, other, valuation]
        if capital is None:
            failures.append([*header, "上期未能完成"])
            continue
        try:
            stats, net, contrib, _, changes = measure(task, year, other, valuation, capital, False)
        except FailedFill as exc:
            if action < 2:
                raise
            failures.append([*header, str(exc)])
            capital = None
            continue
        end = capital + net.sum()
        if action < 2:
            proof = REGISTRY[year, other, model, phase, delay, wealth, costs, rate, valuation, action]
            diff = abs(np.subtract(proof, [capital, end, stats[10], stats[7], stats[8]]))
            assert diff.max() < 1.0e-5
            errors.append([*header, *diff])
        before = capital + np.r_[0.0, net.cumsum()[:-1]]
        paid = net / before
        day = net.reshape(-1, 24).sum(axis=1) / before[::24]
        annual.append(
            [
                *header,
                capital,
                end,
                *stats[:16],
                day.min() * 100.0,
                paid.min() * 100.0,
                contrib.get("LUNAUSDT", 0.0),
                *changes,
            ]
        )
        capital = end
        if year < 2023:
            continue
        if year < 2026:
            curves.append(net)
            continue
        if len(curves) < 3:
            continue
        series = np.concatenate([*curves, net])
        nav = 10000.0 + np.r_[0.0, series.cumsum()]
        assert len(series) == 34896 and abs(nav[-1] - end) < 1.0e-5
        daily = series.reshape(-1, 24).sum(1)
        rate_hour = series / nav[:-1]
        path = [
            *task,
            other,
            series.mean(),
            series.sum(),
            np.max(1.0 - nav / np.maximum.accumulate(nav)) * 100.0,
            100.0 * min(daily / nav[:-1:24]),
            100.0 * min(rate_hour),
            np.log1p(rate_hour).mean() * 1.0e4,
        ]
        paths.append((path, daily))
    return annual, paths, failures, errors


def main(n):
    started = time.time()
    setup()
    tasks = [
        (m, p, d, f, s, k, action)
        for action in range(len(STUDY["规则"]))
        for m in STUDY["方案"]
        for p in range(SCHEDULE[m][0])
        for d in (180, 600)
        for f in (0, 1)
        for s in STUDY["参与率"]
        for k in (0, 1)
    ]
    results = {tasks[0]: trial(tasks[0])}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        batch = {pool.submit(trial, j): j for j in tasks[1:]}
        for f in as_completed(batch):
            results[batch[f]] = f.result()
            if len(results) % 480 == 0:
                print(len(results), time.time() - started, flush=True)
    annual, paths, invalid, tests = ([v for j in tasks for v in results[j][i]] for i in range(4))
    assert len(tests) == len(REGISTRY)
    PREFIX = "方案 相位 延迟 复投 参与率 高成本 措施 "
    YEAR = PREFIX + "年 递补 终止价 "
    DEST.mkdir(exist_ok=True, parents=True)
    out = {}
    for label, header, rows in [
        (
            "annual",
            YEAR
            + "期初 期末 小时 净收益 每小时 最大回撤 最差小时 最差日 成交额 交易成本 资金费 平均持仓 成交数 未完整成交 未成交 未完成额 持仓权益比 超额小时 日跌幅 时跌幅 LUNA 变化目标 改动金额 缩小持仓",
            annual,
        ),
        ("paths", PREFIX + "递补 每小时 净收益 最大回撤 日跌幅 时跌幅 增长基点", [item[0] for item in paths]),
        ("invalid", YEAR + "原因", invalid),
        ("checks", YEAR + "起始误差 结余误差 成交数差 成交支出差 资金费差", tests),
    ]:
        file = DEST / (label + ".csv")
        assert all(len(r) == len(header.split()) for r in rows), label
        write_csv(file, header.split(), rows)
        out[file.name] = digest(file)
    file = DEST / "daily.npz"
    np.savez_compressed(file, days=np.stack([item[1] for item in paths]))
    out[file.name] = digest(file)
    frozen(
        DEST / "proof.json",
        dict(
            script=digest(Path(__file__)),
            plan=KEY,
            engine=digest(Path(__file__).with_name("pressure_bounded_engine.py")),
            cases=len(annual),
            paths=len(paths),
            tests=len(tests),
            failed=len(invalid),
            files=out,
            elapsed=time.time() - started,
        ),
    )
    print("完成", len(annual), len(paths), len(invalid), len(tests), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
