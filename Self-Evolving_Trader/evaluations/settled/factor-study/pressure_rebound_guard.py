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
from pressure_break_engine import run_year, FailedFill

KEY = "c16aa2d3913f20145f5e3f5bbf97c4dee5408a1805bf6ce992d6b8bd02d028df"
PLAN = HOME / "crash-49.json"
STUDY = read(PLAN)["design"]
DEST = HOME / "crash-49"
BASE = HOME / "shared-45"
GOALS = {}
DRAWDOWN = {}
REGISTRY = {}
FIRST = HOME / "earlier-47"
LIMITS = {}


def alarms(price, spans, count):
    days = {}
    for hours in (6, 24, 72):
        shocks = []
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
        days[hours] = np.vstack(shocks)
    flags = np.stack([days[h] >= threshold for h, threshold, *_ in STUDY["规则"]])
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
    proof = read(FIRST / "proof.json")
    assert digest(FIRST / "annual.csv") == proof["receipts"]["annual.csv"]
    old = tab(FIRST / "annual.csv")
    for r in old[old.关持仓 == 0].itertuples():
        REGISTRY[2022, 0, r.版本, r.起点, r.延迟, r.复投, r.高成本, r.参与率, r.终止价] = [
            10000.0,
            10000.0 + r.净收益,
            r.成交数,
            r.交易成本,
            r.资金费,
        ]
    for k in CASES:
        signal(k)
        h, values, _ = CACHED[k]
        DRAWDOWN[k] = alarms(h.series[:, :, :, 3], h.spans, len(h.clock))
        GOALS[k] = (h, {j: values[j] for j in STUDY["方案"]})
    assert digest(BASE / "annual.csv") == read(BASE / "evidence.json")["tables"]["annual.csv"]
    history = tab(BASE / "annual.csv")
    frames = history[(history.连续 == 1) & (history.策略.isin(STUDY["方案"]))]
    for r in frames.itertuples():
        REGISTRY[r.年, r.递补, r.策略, r.起点, r.延迟, r.复投, int(r.费用 == "高成本"), r.参与率, 0.0] = [
            r.起始权益,
            r.结束权益,
            r.成交数,
            r.成交支出,
            r.资金费,
        ]
    print("原口径", len(REGISTRY), flush=True)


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
    _, _, mode, maximum, _ = STUDY["规则"][action]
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
            if action == 0:
                raise
            failures.append([*header, str(exc)])
            capital = None
            continue
        end = capital + net.sum()
        if action == 0:
            proof = REGISTRY[year, other, model, phase, delay, wealth, costs, rate, valuation]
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
    assert len(tests) == sum(
        1
        for k in REGISTRY
        if k[2] in STUDY["方案"] and (k[0] != 2022 or k[-1] == min(FEEDS) or (k[6] == 0 and k[7] == 0.01))
    )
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
            engine=digest(Path(__file__).with_name("pressure_break_engine.py")),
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
