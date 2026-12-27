from __future__ import annotations

import csv, sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from dataclasses import replace
import numpy as np
from sim.rate_audit import estimate
from sim.signals import changes, volatility
from rebound_estimator import (
    OUTPUT as OLD,
    ROOT,
    POOLS,
    SOURCES,
    OMIT,
    TRAIN,
    CACHE,
    MARKS,
    FEES,
    LABELS,
    load_models,
    periods,
    NAMES,
    RULE,
    CHECK,
    features,
    train,
    TrainingBlock,
    sample,
    month_edges,
    utc,
    timestamp,
    normalized,
    write_csv,
    frozen,
    read,
    digest,
)

OUTPUT = OLD / "economics"
PLAN = read(OUTPUT / "plan.json")
TAGS = tuple(PLAN["methods"])


def raw_label(view, first, x):
    p = view.panel
    times = np.arange(first, len(p.time) - RULE["horizon"] - RULE["embargo"], RULE["hour_stride"])
    stop = times + RULE["horizon"]
    valid = view.live[times] & view.live[stop]
    paid = np.cumsum(p.funding, axis=0)
    change = (p.open[stop] - p.open[times] - paid[stop] + paid[times]) / p.open[times]
    movement = np.nanmedian(np.where(valid, change, np.nan), axis=1, keepdims=True)
    y = change - movement
    return TrainingBlock(int(p.time[stop[-1]]) + 3600, x[times - 1 - RULE["lag"]][valid], y[valid, None])


def fit(path, roots):
    history = deque(maxlen=RULE["window"])
    records = []
    for a, b in month_edges(timestamp(RULE["start"]), timestamp(RULE["end"])):
        key = utc(a)[:7]
        view, first = sample(roots[int(key[:4])], "20", a, b)
        x, names, *_ = features(view, first)
        if a >= timestamp(RULE["first_eval"]):
            until = max(r.end for r in history)
            assert len(history) == 12 and until <= a - 86400
            idx = first - 1 - RULE["delay"]
            forecast, coef, n = train(x, int(view.panel.time[idx]), history, idx, len(names))
            with np.load(OLD / path.name / (key + ".npz"), allow_pickle=False) as old:
                assert np.array_equal(view.panel.time, old["times"]) and list(view.panel.symbols) == list(
                    old["symbols"]
                )
                assert until == int(old["until"])
                previous = old["pred"][1]
            records.extend([key, utc(until), n, term, k] for term, k in zip(names, coef, strict=True))
            destination = path / (key + ".npz")
            if destination.exists():
                with np.load(destination, allow_pickle=False) as values:
                    np.testing.assert_allclose(forecast, values["pred"][1], atol=1.0e-10, rtol=0.0)
            else:
                with destination.with_suffix(".partial").open("wb") as buffer:
                    np.savez_compressed(
                        buffer,
                        symbols=view.panel.symbols,
                        pred=np.stack([previous, forecast]),
                        times=view.panel.time,
                        until=until,
                    )
                destination.with_suffix(".partial").replace(destination)
        history.append(raw_label(view, first, x))
    write_csv(path / "coefficients.csv", ["月", "标签截止", "训练数量", "指标", "系数"], records)


def hurdle(view, base, candidate, forecast, grid):
    p = view.panel
    units = 9800.0 * (candidate[grid] - base[grid])
    fee = estimate(
        abs(units),
        p.close[grid],
        view.volume[grid],
        np.broadcast_to(p.ticks, p.open.shape)[grid],
        dict(spread=4.0, slippage=1.0, commission=5.0),
    )
    gain = (forecast[grid] * units).sum(1, keepdims=True)
    limit = 2 * fee.sum(1, keepdims=True)
    assert np.isfinite(gain).all() and np.isfinite(limit).all()
    result = base.copy()
    result[grid] = np.where(gain > limit, candidate[grid], base[grid])
    return result


def checks(rows, mode):
    with (OLD / mode / "monthly.csv").open(encoding="utf-8-sig") as file:
        prior = {(r[0], r[1], int(r[2]), r[3], r[4]): float(r[8]) for r in list(csv.reader(file))[1:]}
    matched = 0
    for r in rows:
        if r[3] in TAGS[:2]:
            label = RULE["versions"][2] if r[3] == TAGS[1] else r[3]
            expected = prior[r[0], r[1], r[2], label, r[4]]
            assert abs(r[8] - expected) < 1.0e-6
            matched += 1
    assert matched == 2592


def test_month(job):
    a, b, mode = job
    key = utc(a)[:7]
    output = OUTPUT / mode
    original = mode == "standard" or key < "2026-01"
    roots = POOLS if original else SOURCES
    cache = CACHE if original else dict(CACHE)
    if not original:
        cache[2026] = TRAIN
    _, models = load_models((ROOT if original else OMIT) / "models", NAMES)
    mo = next(periods(roots, cache, models, a, b, MARKS if original else {}))
    p = mo.view.panel
    with np.load(output / (key + ".npz"), allow_pickle=False) as data:
        assert int(data["until"]) <= a - 86400 and np.array_equal(data["times"], p.time)
        assert list(data["symbols"]) == list(p.symbols)
        extra = data["pred"]
    n = (b - a) // 3600
    stats = []
    paths = np.zeros((2, len(TAGS), 3, n // 24))
    volatility_scale = np.maximum(
        volatility(changes(np.log(p.close), 1), 168) * np.sqrt(RULE["horizon"]), 1.0e-5
    )
    profits = (extra[0] * volatility_scale, extra[1])
    for modelid, name in enumerate(NAMES):
        version = dict(mo.models[name], reinvest=False)
        ctrl = replace(mo, models={name: version})
        short = ctrl.alternative[name]
        assert short.count == 4 and short.interval == 6
        for phase in range(6):
            for lag in (1, 2):
                grid = np.arange(mo.initial + phase - 1 - lag, len(p.time) - 1 - lag, 6)
                base = ctrl.plan(name, phase, lag)
                for idx, label in enumerate(TAGS):
                    if idx:
                        scores = normalized(short.scores) + RULE["tilt"] * normalized(extra[(idx - 1) // 2])
                        alternative = replace(short, scores=scores)
                        unit = replace(ctrl, alternative={name: alternative})
                        target = unit.plan(name, phase, lag)
                        if idx in (2, 4):
                            target = (
                                hurdle(mo.view, base[0], target[0], profits[(idx - 1) // 2], grid),
                                target[1],
                            )
                    else:
                        unit = ctrl
                        target = base
                    assert target[1] == base[1] == 6
                    freq = np.count_nonzero(np.max(abs(target[0][grid] - base[0][grid]), axis=1) > 1.0e-9)
                    for scene in (0, 1) if lag == 1 else (2,):
                        pnl, acct, low, cut = unit.settle(name, phase, lag, FEES[scene], 10000.0, target)
                        assert len(pnl) == n and np.isfinite(pnl).all()
                        equity = 10000.0 + np.r_[0.0, pnl.cumsum()]
                        dd = (1.0 - equity / np.maximum.accumulate(equity)).max()
                        paths[modelid, idx, scene] += pnl.reshape(-1, 24).sum(1) / 6.0
                        stats.append(
                            [
                                key,
                                name,
                                phase,
                                label,
                                LABELS[scene],
                                n,
                                len(grid),
                                freq,
                                pnl.sum(),
                                dd,
                                acct[2],
                                acct[3],
                                acct[4],
                                acct[7] / n,
                                low,
                                int(cut < n),
                            ]
                        )
    print(key, len(stats), flush=True)
    return stats, paths


def assess(rows, paths, tasks):
    out = []
    rng = np.random.default_rng(PLAN["seed"])
    for lo, hi, period in ((0, 24, "2024至2025"), (24, 36, "2026"), (0, 36, "全部")):
        months = [utc(t[0])[:7] for t in tasks[lo:hi]]
        days = np.concatenate(paths[lo:hi], 3)
        n = days.shape[-1]
        start = rng.integers(n, size=(5000, (n + 27) // 28, 1))
        indices = ((start + np.arange(28)) % n).reshape(5000, -1)[:, :n]
        weights = np.stack([np.bincount(row, minlength=n) for row in indices])
        diff = (days[:, 1:, 0] - days[:, :1, 0]).reshape(8, n)
        sampled = weights @ diff.T / (24 * n)
        means = diff.sum(1) / (24 * n)
        risk = np.maximum(1.0e-9, sampled.std(0))
        shifts = np.max(((sampled - means) / risk)[:, [1, 2, 3, 5, 6, 7]], axis=1)
        for i, name in enumerate(NAMES):
            for j, label in enumerate(TAGS[1:], 1):
                k = i * 4 + j - 1
                current = [
                    r
                    for r in rows
                    if r[0] in months and r[1] == name and r[4] == LABELS[0] and r[3] in (TAGS[0], label)
                ]
                nr = len(months)
                old, new = [
                    np.array([r[5:] for r in current if r[3] == case]).reshape(nr, 6, -1)
                    for case in (TAGS[0], label)
                ]
                assert new[:, :, 0].sum() / 6 == n * 24
                d = (new - old)[:, :, 3]
                assert abs(d.sum() / 6 / n / 24 - means[k]) < 1e-7
                up = int((d.sum(0) > 1.0e-7).sum())
                per = int((d.mean(1) > 1.0e-7).sum())
                low, high = np.quantile(sampled[:, k], [0.025, 0.975])
                p = (1 + (shifts >= means[k] / risk[k]).sum()) / 5001 if j != 1 else None
                stats = (days[i, j] - days[i, 0]).mean(1) / 24.0
                out.append(
                    [
                        period,
                        name,
                        label,
                        n * 24,
                        days[i, 0, 0].mean() / 24.0,
                        days[i, j, 0].mean() / 24.0,
                        *stats.tolist(),
                        up,
                        per,
                        low,
                        high,
                        p,
                        new[:, :, 4].max(),
                        new[:, :, 4].max() - old[:, :, 4].max(),
                        int(new[:, :, 2].sum()),
                        int(new[:, :, 10].sum()),
                        np.sort(diff[k])[:-3].sum() / n / 24,
                        (new - old)[:, :, 5].sum() / 6 / n / 24,
                        (new - old)[:, :, 6].sum() / 6 / n / 24,
                    ]
                )
    return out


def main(mode):
    assert (
        mode in ("standard", "removed")
        and digest(OLD / "study.json") == CHECK
        and digest(OUTPUT / "plan.json") == "f14a811c04fb4349fd7575c94c03a12e77815ea3fe07d6e154fbeef70ba76c19"
    )
    assert all(
        digest(ROOT / "models" / name / "model.json") == checksum for name, checksum in RULE["models"].items()
    )
    path = OUTPUT / mode
    path.mkdir(exist_ok=True)
    fit(path, POOLS if mode == "standard" else SOURCES)
    tasks = [(a, b, mode) for a, b in month_edges(timestamp(RULE["first_eval"]), timestamp(RULE["end"]))]
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn")) as pool:
        observations = list(pool.map(test_month, tasks))
    rows = sum([record[0] for record in observations], [])
    paths = [record[1] for record in observations]
    assert len(rows) == 6480
    checks(rows, mode)
    stats = assess(rows, paths, tasks)
    write_csv(
        path / "monthly.csv",
        [
            "月份",
            "原模型",
            "相位",
            "候选",
            "情景",
            "小时",
            "决策",
            "目标变化次数",
            "净收益",
            "最大回撤",
            "费用",
            "资金费支出",
            "成交",
            "仓位",
            "最低估值",
            "耗尽",
        ],
        rows,
    )
    write_csv(
        path / "summary.csv",
        [
            "期间",
            "原模型",
            "候选",
            "自然小时",
            "原每小时",
            "新每小时",
            "增量",
            "成本提高增量",
            "晚一小时增量",
            "获益起点",
            "获益月份",
            "区间下界",
            "区间上界",
            "六组调整后概率",
            "最大回撤",
            "回撤增加",
            "目标变化数",
            "耗尽",
            "去最高三日",
            "成本增量",
            "资金费净支出增量",
        ],
        stats,
    )
    frozen(
        path / "receipts.json",
        {f.name: digest(f) for f in [*sorted(path.glob("*.npz")), *sorted(path.glob("*.csv"))]},
    )
    print(len(rows), len(stats), digest(path / "receipts.json"))


if __name__ == "__main__":
    main(sys.argv[1])
