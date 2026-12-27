from __future__ import annotations

from collections import deque
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import sys
import numpy as np

from assemble import ROOT, POOLS, ARCHIVE, align, apply_patches
from without_lab import BASE as OMIT, TRAIN, SOURCES
from participants import relative
from sim.adaptive import normalized
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_fit import sample, month_edges
from sim.rate_learning import TrainingBlock, fit_ridge
from sim.validate_accounts import periods, load_models
from sim.position_signals import load
from sim.basket import timestamp, utc
from sim.rate_audit import write_csv
from sim.market_state import mean, signals, recent_observations
from sim.signals import changes, volatility
from iteration_study import CACHE, MARKS
from weekday_check import FEES, LABELS

OUTPUT = ROOT / "iteration/rebound"
RULE = read(OUTPUT / "study.json")
CHECK = "d726a009e22f613cf45d6fd239ade85ffdadc548d3f8c17e0839c1d042dffb81"
NAMES = tuple(RULE["models"])
TAGS = RULE["versions"]


def features(view, first):
    p = view.panel
    inventory = load(ARCHIVE, p).entries
    index = align(p, first)
    apply_patches(p, index)
    aux = recent_observations(index, inventory, p)
    state = signals(p, aux)
    lp = np.log(p.close)
    ret = changes(lp, 1)
    scale = np.maximum(volatility(ret, 168), 1e-6)
    flow = (2 * p.buy - p.volume) * p.close
    size = p.volume * p.close
    day = changes(lp, 24) / scale / np.sqrt(24.0)
    morning = changes(lp, 6) / scale / np.sqrt(6.0)
    data = {}
    for h in (6, 24, 168):
        data[f"动量{h}"] = changes(lp, h) / scale / np.sqrt(float(h))
        data[f"主动成交{h}"] = mean(flow, h) / np.maximum(mean(size, h), 1.0)
        data[f"风险{h}"] = np.log(np.maximum(volatility(ret, h), 1e-6))
    data["资金费"] = state.funding
    data["量能"] = state.activity
    data["反弹"] = morning * np.maximum(0.0, -day)
    data["量价偏离"] = morning * state.activity
    data["价格与主动成交"] = day * state.imbalance
    data["卖出与反弹"] = np.maximum(0.0, -state.imbalance) * morning
    cut = len(data)
    for j, name in enumerate(("基差", "持仓增量", "账户", "持仓差异")):
        data[name] = aux[:, :, j]
    data["持仓差异日变化"] = changes(aux[:, :, 3], 24)
    data["持仓和价格"] = aux[:, :, 1] * day
    data["主动成交和基差"] = aux[:, :, 0] * state.imbalance
    transformed = np.stack([relative(v, view.live) for v in data.values()], axis=2)
    assert np.isfinite(transformed).all()
    coverage = (np.isfinite(aux[first - 3 : -3]) & view.live[first - 3 : -3, :, None]).mean((0, 1))
    return transformed, tuple(data), cut, scale, coverage


def labels(view, first, values, scale):
    p = view.panel
    h = RULE["horizon"]
    begin = np.arange(first, len(p.time) - h - RULE["embargo"], RULE["hour_stride"])
    stop = begin + h
    seen = begin - 1 - RULE["lag"]
    available = view.live[begin] & view.live[stop]
    funding = p.funding.cumsum(0)
    change = (p.open[stop] - p.open[begin] - funding[stop] + funding[begin]) / p.open[begin]
    market = np.nanmedian(np.where(available, change, np.nan), axis=1, keepdims=True)
    residual = (change - market) / np.maximum(scale[seen] * np.sqrt(h), 1.0e-5)
    bounded = np.clip(residual, -4.0, 4.0)
    return TrainingBlock(int(p.time[stop[-1]]) + 3600, values[seen][available], bounded[available, None])


def train(data, origin, observations, first, dimensions):
    basis = [TrainingBlock(p.end, p.x[:, :dimensions], p.y) for p in observations]
    mu, sigma, model, design, _ = fit_ridge(basis, origin, RULE["penalty"])
    forecast = np.zeros(data.shape[:2])
    block = data[first:, :, :dimensions].reshape(-1, dimensions)
    estimate = model.predict(np.clip((block - mu) / sigma, -6.0, 6.0))
    forecast[first:] = estimate.reshape(data.shape[0] - first, data.shape[1])
    return forecast, model.coef_.ravel(), len(design)


def fit(path, roots):
    previous = deque(maxlen=RULE["window"])
    start = timestamp(RULE["first_eval"])
    factors = []
    support = []
    for a, b in month_edges(timestamp(RULE["start"]), timestamp(RULE["end"])):
        key = utc(a)[:7]
        view, first = sample(roots[int(key[:4])], "20", a, b)
        columns, terms, cut, risk, availability = features(view, first)
        limit = max((p.end for p in previous), default=0)
        support.append([key, len(view.panel.time) - first, *availability.tolist()])
        if a >= start:
            assert a - 24 * 3600 >= limit and len(previous) == RULE["window"]
            bundle = []
            idx = first - 1 - RULE["delay"]
            origin = int(view.panel.time[idx])
            for label, count in zip(TAGS[1:], (cut, len(terms)), strict=True):
                pred, beta, n = train(columns, origin, previous, idx, count)
                bundle.append(pred)
                factors.extend([key, label, utc(limit), n, term, float(x)] for term, x in zip(terms, beta))
            result = path / (key + ".npz")
            if result.exists():
                with np.load(result, allow_pickle=False) as old:
                    np.testing.assert_allclose(old["pred"], bundle, rtol=0.0, atol=1.0e-10)
            else:
                with result.with_suffix(".part").open("wb") as f:
                    np.savez_compressed(
                        f,
                        pred=np.stack(bundle),
                        symbols=view.panel.symbols,
                        times=view.panel.time,
                        until=limit,
                    )
                result.with_suffix(".part").replace(result)
        previous.append(labels(view, first, columns, risk))
    write_csv(
        path / "coefficients.csv", ["预测月", "模型", "标签最晚时点", "训练行数", "特征", "系数"], factors
    )
    write_csv(path / "coverage.csv", ["月份", "小时", "基差", "持仓量", "全体账户", "持仓差异"], support)
    print("训练完成", len(factors), len(support), flush=True)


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
    paths = np.zeros((2, 3, 3, n // 24))
    for modelid, name in enumerate(NAMES):
        version = dict(mo.models[name], reinvest=False)
        ctrl = replace(mo, models={name: version})
        short = ctrl.alternative[name]
        assert short.count == 4 and short.interval == 6
        for phase in range(6):
            for lag in (1, 2):
                base = ctrl.plan(name, phase, lag)
                for idx, label in enumerate(TAGS):
                    if idx:
                        scores = normalized(short.scores) + RULE["tilt"] * normalized(extra[idx - 1])
                        alternative = replace(short, scores=scores)
                        unit = replace(ctrl, alternative={name: alternative})
                        target = unit.plan(name, phase, lag)
                    else:
                        unit = ctrl
                        target = base
                    grid = np.arange(mo.initial + phase - 1 - lag, len(p.time) - 1 - lag, 6)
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
    rng = np.random.default_rng(RULE["seed"])
    for lo, hi, period in ((0, 24, "2024至2025"), (24, 36, "2026"), (0, 36, "全部")):
        months = [utc(t[0])[:7] for t in tasks[lo:hi]]
        days = np.concatenate(paths[lo:hi], 3)
        n = days.shape[-1]
        start = rng.integers(n, size=(5000, (n + 27) // 28, 1))
        indices = ((start + np.arange(28)) % n).reshape(5000, -1)[:, :n]
        weights = np.stack([np.bincount(row, minlength=n) for row in indices])
        diff = (days[:, 1:, 0] - days[:, :1, 0]).reshape(4, n)
        sampled = weights @ diff.T / (24 * n)
        means = diff.sum(1) / (24 * n)
        risk = np.maximum(1.0e-9, sampled.std(0))
        shifts = np.max((sampled - means) / risk, axis=1)
        for i, name in enumerate(NAMES):
            for j, label in enumerate(TAGS[1:], 1):
                k = i * 2 + j - 1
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
                p = (1 + (shifts >= means[k] / risk[k]).sum()) / 5001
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
    assert mode in ("standard", "removed") and digest(OUTPUT / "study.json") == CHECK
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
    assert len(rows) == 3888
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
            "四组调整后概率",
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
