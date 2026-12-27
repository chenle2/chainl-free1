from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import sys, math, csv
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.basket import utc, timestamp
from sim.rate_fit import month_edges, sample
from sim.adaptive import normalized
from sim.signals import changes, ema, volatility
from sim.position_signals import load
from minute_table import OUT
from decision_trace_full import HOME, STORAGE, PROGRAMS
from signal_recovery import EARLY, DB
from assemble import ARCHIVE
from repair_conditions import repaired
from participants import relative


def terms(view, access, year):
    p = view.panel
    old = load(ARCHIVE, p).entries
    if access in ("expanded", "ordered"):
        new = load(DB if year == 2026 else EARLY, p).entries
        both = np.isfinite(old) & np.isfinite(new)
        np.testing.assert_array_equal(old[both], new[both])
        old = np.where(np.isfinite(new), new, old)
    relative_input = old[:, :, 3] - old[:, :, 4]
    log = np.log(p.close)
    momentum = changes(log, 336) / (volatility(changes(log, 1), 144) * np.sqrt(336))
    carry = 0.35 * normalized(ema(-p.funding / p.open, 336))
    signal = 0.25 * relative(relative_input, view.live)
    adjust = np.where(momentum * carry < 0, 0.0, signal)
    flow = 2 * p.buy - p.volume
    delta = lambda x, w: changes(x.cumsum(axis=0), w)
    imbalance = delta(flow, 6) / np.maximum(1.0e-12, delta(p.volume, 6))
    gain = changes(log, 24)
    rank = momentum + carry
    ranks = lambda vals: np.argsort(np.argsort(vals, axis=1, kind="stable"), axis=1) + 1
    basis = (
        momentum,
        carry,
        signal,
        adjust,
        ranks(rank),
        ranks(rank + adjust),
        np.expm1(gain) * 100,
        imbalance * 100,
        np.expm1(old[:, :, 3]),
        np.expm1(old[:, :, 4]),
    )
    return np.stack(basis, axis=2)


def report(year, access, omit):
    key = f"{access}-{year}-{int(omit)}"
    who = read(HOME / f"{key}.json")
    assert digest(HOME / f"{key}.csv") == who["report"]
    assert digest(OUT / f"{access}-{year}/proof.json") == who["input"]
    calendar = month_edges(
        timestamp(f"{year}-01-01"), min(timestamp(f"{year + 1}-01-01"), timestamp("2026-12-25"))
    )
    store = STORAGE / key
    roots = repaired(omit)
    snapshots = {}
    for a, b in calendar:
        view, start = sample(roots[year], "20", a, b)
        snapshots[a] = (view, start, terms(view, access, year))
    data = []
    totals = []
    for phase in range(6):
        tables = {}
        for stage in range(4):
            for lag in (0, 60, 180):
                path = store / f"{stage}-{phase}-{lag}.npz"
                assert digest(path) == who["paths"][path.name]
                with np.load(path, allow_pickle=False) as archives:
                    for a, b in calendar:
                        stamp = utc(a)[:7]
                        assert tuple(archives[stamp + "-symbols"]) == snapshots[a][0].panel.symbols
                        tables[stage, lag, a] = archives[stamp]
        for source, destination in [(0, 3), (1, 2), (0, 1), (3, 2)]:
            for a, b in calendar:
                view, start, features = snapshots[a]
                p = view.panel
                stamp = utc(a)[:7]
                original = np.stack([tables[source, j, a] for j in (0, 60, 180)])
                altered = np.stack([tables[destination, j, a] for j in (0, 60, 180)])
                dx = altered - original
                net = dx[:, :, :, 2] - dx[:, :, :, 3] - dx[:, :, :, 4]
                assert np.max(np.abs(dx[:, :, :, 5].sum(1) - net.sum(1))) < 1.0e-6
                assert np.max(abs(dx[:, :phase])) < 1.0e-7 if phase else True
                times = np.arange(phase, net.shape[1], 6)
                base = np.add.reduceat(net, times, axis=1)
                avg = base.mean(0)
                price = np.add.reduceat(dx[:, :, :, 2], times, axis=1).mean(0)
                funding = np.add.reduceat(dx[:, :, :, 3], times, axis=1).mean(0)
                fees = np.add.reduceat(dx[:, :, :, 4], times, axis=1).mean(0)
                np.testing.assert_allclose(avg, price - funding - fees, atol=1.0e-7)
                flag = abs(dx[0, times, :, 6]) > 1.0e-7
                active = np.max(abs(dx[:, times, :, 1]), axis=0) > 0.01
                gross = np.maximum(
                    abs(original[:, times, :, 1].mean(0)), abs(altered[:, times, :, 1].mean(0))
                )
                prefix = [year, int(omit), PROGRAMS[source], PROGRAMS[destination], phase, stamp]
                for j, s in enumerate(p.symbols):
                    totals.append(
                        [
                            *prefix,
                            s,
                            int(flag[:, j].sum()),
                            int(active[:, j].sum()),
                            price[:, j].sum(),
                            funding[:, j].sum(),
                            fees[:, j].sum(),
                            avg[:, j].sum(),
                            avg[flag[:, j], j].sum(),
                        ]
                    )
                for pos, j in np.argwhere((abs(avg) >= 0.25) | (abs(dx[0, times, :, 6]) >= 0.005)):
                    k = int(times[pos])
                    stop = min(k + 6, len(p.time) - start)
                    i = k + start
                    t = int(p.time[i])
                    cutoff = i - 2
                    assert p.time[cutoff] == t - 7200
                    z = features[cutoff, j]
                    change = p.close[start + stop - 1, j] / p.open[i, j] - 1
                    data.append(
                        [
                            *prefix,
                            utc(t),
                            utc(t - 3600),
                            p.symbols[j],
                            int(stop - k),
                            float(original[0, k, j, 6]),
                            float(altered[0, k, j, 6]),
                            float(original[:, k, j, 1].mean()),
                            float(altered[:, k, j, 1].mean()),
                            float(dx[:, k, j, 1].mean()),
                            int(flag[pos, j]),
                            *[(float(u) if np.isfinite(u) else "") for u in z],
                            change * 100,
                            price[pos, j],
                            funding[pos, j],
                            fees[pos, j],
                            avg[pos, j],
                            base[:, pos, j].min(),
                            base[:, pos, j].max(),
                        ]
                    )
        print(key, phase, len(data), flush=True)
    header = ["年度", "排除LAB", "原方案", "新方案", "启动", "月"]
    out = HOME / (key + "-blocks.csv")
    detail = HOME / (key + "-credits.csv")
    write_csv(
        detail,
        header
        + [
            "合约",
            "目标变化次数",
            "仓位变化次数",
            "价格损益变化",
            "资金费支出变化",
            "交易成本变化",
            "净收益变化",
            "有目标变化区间净变化",
        ],
        totals,
    )
    write_csv(
        out,
        header
        + [
            "决策",
            "信息截止",
            "合约",
            "小时",
            "原目标占比",
            "新目标占比",
            "原持仓",
            "新持仓",
            "差额",
            "目标变化",
            "动量",
            "资金费项",
            "持仓差标准分乘权重",
            "生效调整",
            "原排名",
            "调整排名",
            "24小时涨跌%",
            "6小时主动量差%",
            "大户多空比减一",
            "全体多空比减一",
            "随后涨跌%",
            "价格损益变化",
            "资金费支出变化",
            "执行成本变化",
            "净收益变化",
            "最小",
            "最大",
        ],
        data,
    )
    frozen(
        HOME / (key + "-accounting.json"),
        dict(
            source=digest(HOME / f"{key}.json"),
            credits=digest(detail),
            blocks=digest(out),
            cases=len(data),
            threshold=0.25,
            weight=0.005,
        ),
    )
    print(len(totals), len(data))


if __name__ == "__main__":
    report(int(sys.argv[1]), sys.argv[2], bool(int(sys.argv[3])))
