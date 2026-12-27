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
from pressure_prior_liquidity import matched_inputs, adjust
from pressure_shared_funds import blend
from pressure_prepared import STORAGE, load_cache, view_at, RULES as SAFETY
from pressure_bounded_engine import run_year, FailedFill

KEY = "096b8136fadff3d43f1b7e6a7ebd748f3bafb808cdb178762cb6763cda118060"
PLAN = HOME / "order-netting-64.json"
STUDY = read(PLAN)["design"]
DEST = HOME / "order-netting-64"
DETAIL = HOME / "positions-54"
WEIGHTS = {}
REGISTRY = {}
ACTIVITY = []


def build(key):
    src, weights, _, _, _ = STORAGE[key]
    f = HOME / "coverage-59" / f"context-{key[0]}-{key[1]}.npz"
    assert digest(f) == read(f.parent / "overview.json")["tables"][f.name]
    with np.load(f, allow_pickle=False) as z:
        np.testing.assert_array_equal(src.clock, z["clock"])
        np.testing.assert_array_equal(src.symbols[src.spans[:, 0]], z["symbols"])
        x = -z["state"][:, :, 6]
    _, mean, eligible = matched_inputs(x, src.spans, 6)
    valid = np.isfinite(x)
    valid &= valid.sum(axis=1, keepdims=True) >= 16

    def weight(w, kind):
        if kind == 0:
            return w
        if kind == 1:
            return adjust(w, x, valid, 0.75)
        return adjust(w, mean, eligible, 0.75)

    for model in STUDY["方案"]:
        initial = weights[{36: 26, 56: 47}[model]]
        combined = {period: blend(initial, src.spans, period) for period in [1, 2, 3, 6]}
        np.testing.assert_allclose(combined[2], weights[model], rtol=0.0, atol=1.0e-13)
        shifted = {category: weight(initial, category) for category in (1, 2)}
        cache = {}
        pending = []
        for action, (kind, step, cutoff, individual, label) in enumerate(STUDY["选项"]):
            lookup = kind, step, individual
            if lookup not in cache:
                if individual:
                    cache[lookup] = blend(shifted[kind], src.spans, step)
                else:
                    cache[lookup] = weight(combined[step], kind)
            target = cache[lookup]
            assert (
                np.isfinite(target).all()
                and abs(target).max() <= 0.2500001
                and abs(target).sum(1).max() <= 1.000001
            )
            np.testing.assert_allclose(target.sum(1), combined[step].sum(1), atol=1.0e-8, rtol=0.0)
            change = np.abs(target - combined[step]).sum(1)
            ACTIVITY.append(
                [*key, model, action, int((change > 1.0e-8).sum()), float(change.mean()), float(change.max())]
            )
            pending.append(target)
        WEIGHTS[(*key, model)] = pending


def setup():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    STORAGE.update(load_cache())
    for key in [(2022, 0), *CASES]:
        build(key)
    for folder, mapping in [("turnover-57", {0: 9, 47: 25}), ("liquidity-time-62", {10: 41})]:
        base = HOME / folder
        assert digest(base / "annual.csv") == read(base / "proof.json")["files"]["annual.csv"]
        df = tab(base / "annual.csv")
        selection = df[df.措施.isin(mapping) & df.方案.isin(STUDY["方案"])]
        for r in selection.itertuples():
            REGISTRY[
                r.年, r.递补, r.方案, r.相位, r.延迟, r.复投, r.高成本, r.参与率, r.终止价, mapping[r.措施]
            ] = [r.期初, r.期末, r.成交数, r.交易成本, r.资金费]
    assert len(REGISTRY) == 1920
    print("基准核对", len(REGISTRY), flush=True)


def measure(task, year, other, valuation, cash, record):
    model, phase, delay, wealth, rate, costs, action = task
    _, step, turn, _, _ = STUDY["选项"][action]
    key = year, other
    source = view_at(key, valuation)
    target = WEIGHTS[year, other, model][action]
    depth = STORAGE[key][3][delay, rate]
    shock = STORAGE[key][4][STUDY["预防"]]
    _, mode, _, _, maximum = SAFETY["规则"][STUDY["预防"]]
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
    FEEDS = STORAGE[2022, 0][2]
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
            if action in (9, 25, 41):
                raise
            failures.append([*header, str(exc)])
            capital = None
            continue
        end = capital + net.sum()
        if action in (9, 25, 41):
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
        for action in range(len(STUDY["选项"]))
        for m in STUDY["方案"]
        for p in range(STUDY["选项"][action][1])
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
        ("changed", "年 递补 方案 措施 信号改变小时 调整比例均值 最大变化", ACTIVITY),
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
