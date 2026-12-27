from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from allocate_period import (
    OUT,
    HERE,
    folds,
    load_train,
    sample,
    POOLS,
    MARKS,
    minute_path,
    TradingMonth,
    MEMBERS,
    CONDITIONS,
    FRICTION,
    write_csv,
    PathResult,
    risk_metrics,
)
from regime_odds import estimator
from sim.regime_learning import summarize

BASE = MEMBERS[1]
SHORT = MEMBERS[0]
OUTSIDE = ("aligned.growth-rate", "aligned.equal-long", "participation.global-accounts-buffer")
ACTIONS = (BASE, SHORT, *OUTSIDE)
INDEX = (0, 1, 2)


def load_stack(f):
    with np.load(HERE / f, allow_pickle=False) as b:
        assert np.array_equal(b["horizons"], [1, 6, 24])
        return {
            key: b[key] for key in ("returns", "instant", "delayed", "start", "end", "instruments", "names")
        }


def historical(names, start):
    by_month = []
    for name in names:
        part = load_stack(name)
        value = np.einsum("nsc,nhc->nhs", part["instant"], part["returns"])
        by_month.append(value * 1.0e4)
    return np.concatenate(by_month, axis=0)


def price_scores(train, y, start, cur):
    signals = []
    for j, h in enumerate((1, 6, 24)):
        active = (train["clock"] + (h + 24) * 3600 <= start) & np.isfinite(y[:, j, :]).all(1)
        labels = y[active, j, :] / h
        clock = train["clock"][active]
        assert clock[-1] + h * 3600 < start - 2 * 3600
        weights = 2 ** (-(start - clock) / (86400 * 180))
        group = clock // 604800
        prior, spread, _ = summarize(labels, np.ones(len(labels)), group, weights)
        columns = train["x"][active]
        outputs = []
        for field in ("x", "x_late"):
            reduced = estimator(columns[:, :25], labels, cur[field][:, :25], weights, 1.0)
            richer = estimator(columns, labels, cur[field], weights, 1.0)
            outputs.append(
                np.stack(
                    [
                        np.broadcast_to(prior - 0.65 * spread, reduced.shape),
                        reduced - 0.65 * spread,
                        richer - 0.65 * spread,
                    ]
                )
            )
        signals.append(np.stack(outputs))
    return np.stack(signals)


def guard(eligible, w, score, base, width, duration, cost, retain):
    reference = w[:, base]
    hold = np.zeros_like(reference[0])
    count = 0
    spread = []
    output = np.zeros_like(reference)
    current = base
    chosen = Counter()
    for i in range(len(reference)):
        row = w[i]
        anchor = reference[i]
        utility = score[i].copy()
        cost_in = abs(row - hold).sum(1)
        cost_out = abs(row - anchor).sum(1)
        utility -= cost * (cost_in + cost_out) / duration
        if retain != 0:
            utility[current] += retain / duration
        best = int(eligible[np.argmax(utility[eligible])])
        if utility[best] <= utility[base] + 1.0e-8:
            best = base
        output[i] = anchor * (1.0 - width) + width * row[best]
        hold = output[i].copy()
        current = best
        chosen[best] += 1
        count += int(best != base)
        spread.append(float(utility[best] - utility[base]))
    return output, count / len(reference), len(chosen), np.mean(spread)


def routes(names, raw, scores, rows):
    base = names.index(BASE)
    short = names.index(SHORT)
    active = raw[rows]
    width = 0.25
    none = np.zeros_like(active[:, :1, :])
    weights = np.concatenate([active, none], axis=1)
    exact = np.arange(weights.shape[1])
    candidates = np.array([names.index(name) for name in ACTIONS] + [len(names)])
    fixed = np.array([base, short, len(names)])
    yield "保持动量", active[:, base], 0.0, 1, 0.0
    yield "固定四分之一岭回归", 0.75 * active[:, base] + 0.25 * active[:, short], 1.0, 2, 0.0
    for i, duration in enumerate((1, 6, 24)):
        prior, rates, full = scores[i][:, rows, :]
        blend = prior * 0.5 + rates * 0.25 + full * 0.25
        for group, indices in (("三项", fixed), ("六项", candidates), ("全部", exact)):
            for method, matrix in (("量价", rates), ("含持仓", full), ("混合", blend)):
                observed = np.column_stack([matrix, np.zeros(len(rows))])
                path = guard(indices, weights, observed, base, width, duration, 8.0, 0.0)
                yield f"{duration}时{group}{method}", *path
                if method != "混合" or duration != 6:
                    continue
                for fee in (0.0, 4.0, 16.0):
                    path = guard(indices, weights, observed, base, width, duration, fee, 0.0)
                    yield f"{duration}时{group}{method}成本{fee:.0f}", *path


def simulate(task):
    group, early, target = task
    _, now, train = load_train(early, target)
    panel = load_stack(target)
    names = panel["names"].tolist()
    a, b = int(panel["start"]), int(panel["end"])
    expected = price_scores(train, historical(early, a), a, now)
    view, start = sample(POOLS[int(target[:4])], "20", a, b)
    assert tuple(panel["instruments"]) == view.panel.symbols
    stress = {
        date: minute_path(path, view.panel, date, date + 86400)
        for date, path in MARKS.items()
        if a <= date < b
    }
    mo = TradingMonth(
        a,
        b,
        view,
        start,
        {"test": dict(capital=10000.0, threshold=0.005, reinvest=False)},
        {},
        None,
        {},
        {},
        {},
        stress,
    )
    hours = (b - a) // 3600
    output = []
    for delay, src in enumerate(("instant", "delayed")):
        for phase in range(6):
            ix = np.arange(phase, hours, 6)
            for tag, selected, amount, diversity, advantages in routes(
                names, panel[src], expected[:, delay], ix
            ):
                w = np.zeros_like(view.panel.close)
                w[ix + start - 2 - delay] = selected
                if np.max(np.abs(selected).sum(1)) > 1.0001:
                    raise ValueError("敞口超限")
                for tier in (0, 1) if delay == 0 else (2,):
                    delta, stats, low, end = mo.settle(
                        "test", phase, delay + 1, FRICTION[tier], 10000.0, (w, 6)
                    )
                    score = risk_metrics(
                        PathResult(delta, stats[2], stats[3], stats[4], stats[7], end, low), 10000.0
                    )
                    output.append(
                        [
                            target[:7],
                            phase,
                            CONDITIONS[tier],
                            tag,
                            hours,
                            *score.tolist(),
                            amount,
                            diversity,
                            advantages,
                        ]
                    )
    print(target, len(output), flush=True)
    return output


if __name__ == "__main__":
    tasks = list(folds("liquid"))
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as pool:
        rows = sum(pool.map(simulate, tasks, chunksize=3), [])
    write_csv(
        OUT / "guard.csv",
        [
            "月份",
            "启动小时",
            "场景",
            "方案",
            "时长",
            "净收益",
            "最大回撤",
            "费用",
            "资金费",
            "成交数",
            "持仓均值",
            "净值耗尽",
            "不利估值最低",
            "亏损合计",
            "盈利合计",
            "决策偏离率",
            "不同策略数",
            "模型预测差异",
        ],
        rows,
    )
    print(len(rows), sum(row[11] >= 0 for row in rows))
