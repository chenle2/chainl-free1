from __future__ import annotations
import math
from statistics import median
from pathlib import Path
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read
from sim.rate_audit import estimate
from breadth_memory import ROOT, path, broker_for, HOUR, check

KEY = "78d8ab0a1996107334a03dadaaa7c20b90caefed47d105ec5e01763fbeee25f5"
SPEC = ROOT / "review-horizons.json"
DIR = ROOT / "review-horizons"
PRIOR = ROOT / "breadth-memory"
HORIZONS = (5, 6, 11, 17)
HEADER = "时间 观测小时 可比 既往数 通过 经验最近结束 维持比较均值 维持比较中位 分散比较均值 分散比较中位 原账户净收益 定向减仓增量 相对分散增量 定向减仓价格影响 定向减仓费用影响 定向减仓资金费影响 定向减仓估值准备影响 截止总持仓差 截止净持仓差 持仓数量差异数 后续首次调仓差额 与维持名义额绝对差 与分散名义额绝对差"


def design():
    check()
    data = read(SPEC)
    assert digest(SPEC) == KEY and data["design"]["look"] == list(HORIZONS)
    assert all(digest(Path(k)) == v for k, v in data["sources"].items())
    info = read(PRIOR / "review.json")
    assert len(info["evidence"]) == 12 and all(
        digest(PRIOR / n / "receipt.json") == v for n, v in info["evidence"].items()
    )


def classify(eligible, t, h):
    chosen = []
    cutoff = t - HOUR
    for when, comparable, first, second in reversed(eligible):
        if not comparable or when + h * HOUR > cutoff:
            continue
        chosen.append((when, first, second))
        cutoff = when
        if len(chosen) == 12:
            break
    if not chosen:
        return [0, 0, None, None, None, None, None]
    stats = []
    for i in [1, 2]:
        values = [v[i] for v in chosen]
        stats.extend([math.fsum(values) / len(values), median(values)])
    assert all(a[0] >= b[0] + h * HOUR for a, b in zip(chosen, chosen[1:]))
    return [len(chosen), int(len(chosen) >= 4 and min(stats) > 1e-7), chosen[0][0] + h * HOUR, *stats]


def costs(view, rows, held, prior, reserve, k):
    p = view.panel
    begin = 960 + k
    end = begin + len(rows)
    previous = np.vstack([prior, held[:-1]])
    opened = p.open[begin:end]
    close = p.close[begin:end]
    early = p.close[begin - 1 : end - 1]
    mark = (previous * (opened - early) + held * (close - opened)).sum(1)
    value = np.asarray([r[1:] for r in rows])
    expense = value[:, 3].copy()
    funding = value[:, 4]
    remaining = value[:, 5].copy()
    if end == len(p.time):
        expense[-1] += remaining[-1]
        remaining[-1] = 0.0
    movement = np.diff(np.r_[reserve, remaining])
    matrix = np.column_stack([mark, -expense, -funding, -movement, value[:, 0]])
    np.testing.assert_allclose(matrix[:, :4].sum(1), value[:, 0], rtol=0, atol=1.0e-6)
    np.testing.assert_allclose((previous * p.funding[begin:end]).sum(1), funding, rtol=0, atol=1e-6)
    return matrix


def trace(month, model, lag, quotes, baseline, k):
    begin, finish, v, signal, active = month
    old_rows, _, _, old_units, _, _, _ = baseline
    p = v.panel
    opening = 960 + k
    initial = old_units[k - 1]
    end = min(len(active), k + 17)
    funds = old_rows[k - 1][2]
    price = p.close[opening - 1]
    tick = np.broadcast_to(p.ticks, p.open.shape)[opening - 1]
    reserve = estimate(abs(initial) * price, price, v.volume[opening - 3], tick, model["scenario"]["costs"])
    assert abs(reserve.sum() - old_rows[k - 1][6]) < 1.0e-6
    states = {}
    orders = {}
    for mode in [0, 1, 3]:
        broker = broker_for(lag, model, quotes, [month])
        broker.steps = dict(zip(p.symbols, v.step, strict=True))
        trials = {} if not mode else {k: mode}
        rows, transactions, _, positions, _, _, receipts = path(
            v, model, begin, finish, signal, active, broker, funds, k, end, initial, reserve, trials
        )
        if mode == 0:
            np.testing.assert_allclose(positions, old_units[k:end], rtol=0, atol=1e-8)
            np.testing.assert_allclose(
                np.array([r[1:] for r in rows]),
                np.array([r[1:] for r in old_rows[k:end]]),
                rtol=0,
                atol=1.0e-6,
            )
        matrix = costs(v, rows, positions, initial, reserve.sum(), k)
        states[mode] = matrix, positions
        orders[mode] = receipts[0][5] if receipts else 0.0
        assert len(transactions) == len(broker.records)
    gap = min(orders[1], orders[3]) > 1.0e-8 and abs(orders[3] / orders[1] - 1.0) <= 0.01
    return states, int(gap)


def evaluate(k, month, model, delay, quotes, old, source, histories):
    p = month[2].panel
    stamp = int(p.time[k + 960])
    assert stamp == source.时间
    states, paired = trace(month, model, delay, quotes, old, k)
    assert paired == source.可比
    a, original = states[0]
    b, trim = states[1]
    c, even = states[3]
    assert abs(a[:5, 4].sum() - source.动作0五小时) < 1.0e-6
    assert abs(b[:5, 4].sum() - source.动作1五小时) < 1.0e-6
    assert abs(c[:5, 4].sum() - source.动作3五小时) < 1.0e-6
    choices = {}
    details = []
    q = month[2]
    for h in HORIZONS:
        info = classify(histories[h], stamp, h)
        choices[h] = info[1]
        if h == 5:
            assert choices[h] == source.通过 and info[0] == source.既往数
        if len(a) < h:
            continue
        diff = (b[:h] - a[:h]).sum(0)
        other = (b[:h] - c[:h]).sum(0)
        assert abs(diff[4] - diff[:4].sum()) < 1.0e-6
        histories[h].append((stamp, paired, diff[4], other[4]))
        mark = p.close[k + 960 + h - 1]
        residual = (trim[h - 1] - original[h - 1]) * mark
        gross = (np.abs(trim[h - 1]) - np.abs(original[h - 1])) @ mark
        different = int((np.abs(trim[h - 1] - original[h - 1]) > q.step * 1.0e-6).sum())
        first = b[5, 4] - a[5, 4] if h >= 6 else None
        details.append(
            [
                stamp,
                h,
                paired,
                *info,
                a[:h, 4].sum(),
                diff[4],
                other[4],
                *diff[:4],
                gross,
                residual.sum(),
                different,
                first,
                abs((trim[h - 1] - original[h - 1]) * mark).sum(),
                abs((trim[h - 1] - even[h - 1]) * mark).sum(),
            ]
        )
    return choices, details
