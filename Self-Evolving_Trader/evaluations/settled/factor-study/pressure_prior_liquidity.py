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
from sim.position_overlay import distribute
from sim.position_signals import standardized
from pressure_prepared import STORAGE, PARAMS as SCHEDULE, load_cache, view_at, RULES as SAFETY
from pressure_bounded_engine import run_year, FailedFill

KEY = "84362e01e8d3abbbd4fa9d0fa685a49908ad6e5fc6c7f0c5c6dced7f2ce73dfb"
PLAN = HOME / "liquidity-time-62.json"
STUDY = read(PLAN)["design"]
DEST = HOME / "liquidity-time-62"
DETAIL = HOME / "positions-54"
WEIGHTS = {}
REGISTRY = {}
ACTIVITY = []


def matched_inputs(x, spans, lag):
    prior = np.full_like(x, np.nan)
    history = np.full_like(x, np.nan)
    counted = np.zeros_like(x, dtype=bool)
    for a, b in spans:
        source = x[a:b]
        prior[a + lag : b] = source[:-lag]
        finite = np.isfinite(source)
        complete = np.vstack([np.zeros_like(source[:1]), np.cumsum(finite, axis=0)])
        sums = np.vstack([np.zeros_like(source[:1]), np.cumsum(np.where(finite, source, 0.0), axis=0)])
        history[a + lag : b] = (sums[lag:-1] - sums[: -lag - 1]) / lag
        counted[a + lag : b] = (complete[lag:-1] - complete[: -lag - 1]) == lag
        for pivot in (lag, lag + 10, len(source) - 1):
            col = finite[pivot - lag : pivot].all(axis=0)
            np.testing.assert_allclose(
                history[a + pivot, col], source[pivot - lag : pivot, col].mean(0), atol=1.0e-10, rtol=0.0
            )
    valid = counted & np.isfinite(x)
    valid &= valid.sum(axis=1, keepdims=True) >= 16
    return prior, history, valid


def adjust(base, raw, valid, strength):
    if strength == 0.0:
        return base.copy()
    score = np.clip(standardized(np.where(valid, raw, np.nan)), -2.0, 2.0)
    eligible = valid & (base < 0.0)
    amount = np.where(eligible, -base, 0.0)
    total = amount.sum(axis=1, keepdims=True)
    desired = amount * np.exp(strength * score)
    shares = distribute(desired, total, 0.25)
    shares = np.where(eligible.sum(axis=1, keepdims=True) > 1, shares, amount)
    np.testing.assert_allclose(shares.sum(1, keepdims=True), total, atol=1.0e-9, rtol=0.0)
    final = np.where(eligible, -shares, base)
    assert not (final * base < 0.0).any() and np.max(abs(final)) <= 0.2500001
    return final


def build(key):
    src, weights, _, _, _ = STORAGE[key]
    f = HOME / "coverage-59" / f"context-{key[0]}-{key[1]}.npz"
    assert digest(f) == read(f.parent / "overview.json")["tables"][f.name]
    with np.load(f, allow_pickle=False) as z:
        np.testing.assert_array_equal(src.clock, z["clock"])
        np.testing.assert_array_equal(src.symbols[src.spans[:, 0]], z["symbols"])
        x = -z["state"][:, :, 6]
    masks = {k: matched_inputs(x, src.spans, k) for k in (6, 24, 72, 168)}
    for model in STUDY["方案"]:
        base = weights[model]
        output = []
        for action, (lag, mode, strength, label) in enumerate(STUDY["选项"]):
            current = x
            active = np.isfinite(x)
            active &= active.sum(axis=1, keepdims=True) >= 16
            if lag:
                old, mean, active = masks[lag]
                if mode == 2:
                    current = old
                if mode == 3:
                    current = x - old
                if mode == 4:
                    current = mean
                if mode == 5:
                    current = x - mean
                if mode == 6:
                    current = (x + mean) / 2
            targets = adjust(base, current, active, strength)
            change = np.abs(targets - base).sum(axis=1)
            ACTIVITY.append(
                [*key, model, action, int((change > 1.0e-8).sum()), float(change.mean()), float(change.max())]
            )
            output.append(targets)
        WEIGHTS[(*key, model)] = np.stack(output)


def setup():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    STORAGE.update(load_cache())
    for key in [(2022, 0), *CASES]:
        build(key)
    base = HOME / "turnover-57"
    assert digest(base / "annual.csv") == read(base / "proof.json")["files"]["annual.csv"]
    df = tab(base / "annual.csv")
    selection = df[df.措施.isin([0, 2, 47]) & df.方案.isin(STUDY["方案"])]
    for r in selection.itertuples():
        REGISTRY[
            r.年,
            r.递补,
            r.方案,
            r.相位,
            r.延迟,
            r.复投,
            r.高成本,
            r.参与率,
            r.终止价,
            {0: 0, 2: 1, 47: 2}[r.措施],
        ] = [r.期初, r.期末, r.成交数, r.交易成本, r.资金费]
    assert len(REGISTRY) == 1920
    print("基准核对", len(REGISTRY), flush=True)


def measure(task, year, other, valuation, cash, record):
    model, phase, delay, wealth, rate, costs, action = task
    step, turn = SCHEDULE[model]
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
            if action < 3:
                raise
            failures.append([*header, str(exc)])
            capital = None
            continue
        end = capital + net.sum()
        if action < 3:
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
