from __future__ import annotations
import sys
import time
from pathlib import Path
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, CASES, tab
from pressure_inputs import load_data
from pressure_spreads import tables
from pressure_capital import rules, CHOICES, LIMIT
from pressure_engine import run_year as original, FailedFill
from pressure_exit_engine import run_year

KEY = "07e6813bc8e7814b1c6dedaea1e728e06fa7d374091662424d526ac5baa6512b"
PLAN = HOME / "exit-17.json"
OUT = HOME / "exit-17"
CONTROL = HOME / "capital-01"
METHODS = read(PLAN)["design"]["方案"]
TIMING = (0, 1, 2, 3, 6, 2, 3, 6, 6, 6, 0, 3, 3)
CACHED = {}


def capacity(series, n):
    cash = series[: 958 + n, :, 3] * series[: 958 + n, :, 4]
    history = np.lib.stride_tricks.sliding_window_view(cash, 24, axis=0)[935 : 935 + n]
    assert history.shape == (n, 20, 24)
    np.testing.assert_array_equal(history[:, :, -1], cash[958:])
    return np.quantile(history, 0.10, axis=2)


def open_inputs(key):
    src = load_data(*key, True)
    extra = tables(src)[2]
    weights = []
    minimum = []
    for ix, (a, b) in enumerate(src.spans):
        vals = rules(src.targets[a:b, 0], src.series[ix], extra[ix])
        weights.append(vals)
        minimum.append(capacity(src.series[ix], b - a))
    CACHED[key] = src, np.concatenate(weights, axis=1), np.ascontiguousarray(np.vstack(minimum))


def annual(key, principal, idx, phase, lag, rule, details):
    src, plans, capacity = CACHED[key]
    spec = np.array([principal, 10000.0, 1.0, 7.5, 2.0, 4.0, 0.05, LIMIT[idx]])
    active = np.arange(len(src.clock)) % 6 == phase
    args = [src, plans[idx], active, lag, spec, details]
    try:
        outcome = run_year(*args, rule, TIMING[rule], capacity)
    except FailedFill as exc:
        if rule == 0:
            try:
                original(*args)
            except FailedFill as err:
                assert str(exc) == str(err)
                raise
            raise AssertionError("参考程序未复现相同未成交")
        raise
    if rule == 0:
        score, net, _, _ = original(*args)
        np.testing.assert_allclose(outcome[1], net, rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(outcome[0], score, rtol=0.0, atol=1.0e-5)
    return outcome


def job(item):
    idx, p, lag, low, high = item
    tag, version = CHOICES[idx]
    missing = []
    scores = []
    yearly = []
    daily = []
    for mode in range(low, high):
        title = METHODS[mode]
        prefix = [idx, tag, version, mode, title, p, lag]
        chunks = []
        capital = 10000.0
        previous = None
        main = []
        for y, o in CASES:
            if y == 2026:
                if o:
                    capital = previous
                else:
                    previous = capital
            if capital is None:
                missing.append([*prefix, y, o, "此前未退出"])
                continue
            try:
                stats, net, _, _ = annual((y, o), capital, idx, p, lag, mode, False)
            except FailedFill as err:
                missing.append([*prefix, y, o, str(err)])
                capital = None
                continue
            yearly.append([*prefix, y, o, capital, *stats[:16]])
            capital += net.sum()
            if y < 2026:
                chunks.append(net)
                main.append(stats)
                continue
            assert len(chunks) == 3
            curve = np.concatenate(chunks + [net])
            assert len(curve) == 34896 and abs(10000.0 + curve.sum() - capital) < 1.0e-5
            series = main + [stats]
            nav = 10000.0 + np.r_[0.0, curve.cumsum()]
            dd = 100 * (1.0 - nav / np.maximum.accumulate(nav)).max()
            day = curve.reshape(-1, 24).sum(1)
            daily.append(day)
            scores.append(
                [
                    *prefix,
                    o,
                    curve.sum(),
                    curve.mean(),
                    dd,
                    day.min(),
                    curve.min(),
                    100.0 * np.min(day / nav[:-1:24]),
                    100.0 * np.min(curve / nav[:-1]),
                    np.mean(np.sort(day)[:73]),
                    nav.min(),
                    capital,
                    sum(r[9] * r[0] for r in series) / len(curve),
                    max(r[14] for r in series),
                    *[sum(r[i] for r in series) for i in (6, 7, 8, 10, 11, 12, 15)],
                ]
            )
    return missing, scores, yearly, daily


def main(n):
    assert 0 <= n <= 32 and len(METHODS) == len(TIMING) == 13 and digest(PLAN) == KEY
    assert all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    assert not (OUT / "report.json").exists()
    begin = time.time()
    open_inputs((2023, 0))
    test = annual((2023, 0), 10000.0, 0, 0, 180, 0, True)
    assert test[3].shape == (8760, 20, 7)
    print("原始起点", test[0][:4], flush=True)
    if not n:
        return
    for entry in CASES[1:]:
        open_inputs(entry)
    print("输入", time.time() - begin, flush=True)
    jobs = [
        (j, p, lag, lo, min(lo + 7, len(METHODS)))
        for j in range(len(CHOICES))
        for p in range(6)
        for lag in (180, 600)
        for lo in range(0, len(METHODS), 7)
    ]
    results = {}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        pending = {pool.submit(job, j): j for j in jobs}
        for task in as_completed(pending):
            results[pending[task]] = task.result()
            if len(results) % 15 == 0:
                print(len(results), flush=True)
    failed, accounts, logs, days = ([r for j in jobs for r in results[j][i]] for i in range(4))
    assert len(failed) + len(logs) == 14 * 12 * 5 * 13 and len(accounts) == len(days)
    OUT.mkdir(exist_ok=True, parents=True)
    tables = {}
    prefix = "编号 来源 策略 版本 调整 起点 延迟 "
    for stem, fields, rows in [
        ("unfilled", "年份 递补 原因", failed),
        (
            "annual",
            "年份 递补 起始资金 小时 净收益 每小时 最大回撤 最差小时 最差日 调仓额 成交支出 资金费 平均持仓 成交数 部分 未成交 未成交额 最大敞口比 超额小时",
            logs,
        ),
        (
            "paths",
            "递补 净收益 每小时 最大回撤 最差日 最差小时 最差日收益率 最差小时收益率 最差百分之五日均值 最低权益 期末权益 平均持仓 最大敞口比 调仓额 成交支出 资金费 成交数 部分 未成交 超额小时",
            accounts,
        ),
    ]:
        path = OUT / (stem + ".csv")
        headings = (prefix + fields).split()
        assert all(len(row) == len(headings) for row in rows)
        write_csv(path, headings, rows)
        tables[path.name] = digest(path)
    f = OUT / "days.npz"
    np.savez_compressed(f, gain=np.stack(days))
    tables[f.name] = digest(f)
    paths = tab(OUT / "paths.csv")
    ref = tab(CONTROL / "rates.csv")
    left = ref[(ref.复投 == 1) & (ref.连续 == 1)].set_index(["编号", "起点", "延迟", "递补"]).sort_index()
    right = paths[paths.版本 == 0].set_index(["编号", "起点", "延迟", "递补"]).sort_index()
    assert left.index.equals(right.index)
    np.testing.assert_allclose(
        left[["每小时", "净收益", "最大回撤", "最差日"]],
        right[["每小时", "净收益", "最大回撤", "最差日"]],
        atol=1e-5,
        rtol=0,
    )
    frozen(
        OUT / "report.json",
        dict(
            key=KEY,
            code=digest(Path(__file__)),
            engine=digest(Path(__file__).with_name("pressure_exit_engine.py")),
            tables=tables,
            hours=34896,
            completed=len(logs),
            failures=len(failed),
            matched=len(left),
            time=time.time() - begin,
        ),
    )
    print("路径", len(logs), len(failed), "已复核", len(left), time.time() - begin)
    print("各版本完成率", paths.groupby("版本").size().to_dict())


if __name__ == "__main__":
    main(int(sys.argv[1]))
