from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
import csv
import numpy as np

from sim.rate_audit import write_csv
from sim.basket import utc
from sim.net_rate import weights
from short_count import replay
from conflicting_inputs import choices
from weekday_protection import CHOICES
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from assemble import ROOT
from rollover_trial import source
from weekday_check import FEES, LABELS

OUT = ROOT / "iteration/blended"
STUDY = read(OUT / "plan.json")
HEADS = STUDY["rules"]
NAMES = tuple(STUDY["reference"])
BUDGETS = ("固定", "复投")


def variation(market, name):
    candidates = {}
    for label, features in choices(market.view):
        if label == "仅动量与资金费":
            np.testing.assert_array_equal(weights(features, 1, "both", 2), market.neutral[name])
        if label == "方向冲突停用":
            candidates[1] = weights(features, 1, "both", 2)
            break
    return candidates[1]


def decide(blend, group, signals, week, phase, lag):
    if week:
        first = blend.initial + phase
        start = first - 1 - lag
        days = (blend.view.panel.time // 86400 + 3) % 7
        index = np.arange(start + 48, len(signals) - lag - 1)
        when = CHOICES[utc(blend.start)[:7], phase][1]
        assert all(CHOICES[utc(blend.start)[:7], p][1] == when for p in range(48))
        slots = index[days[index + lag + 1] == when]
        assert not np.any(days[slots + lag + 1 - 48] == when)
        new = signals.copy()
        new[slots] = signals[slots - 48]
        signals = new
    return replace(blend, neutral={group: signals}).plan(group, phase, lag)


def analyze(job):
    year, removed, group = job
    _, _, months, _, a, b = source(year, removed, group)
    summary = []
    contracts = []
    monthly = []
    n = (b - a) // 3600
    curves = np.zeros((len(HEADS), 6, 2, 3, n // 24))
    stages = months
    adjusted = {mo.start: variation(mo, group) for mo in stages}
    for case, number in enumerate(HEADS):
        for phase in range(6):
            targets = {
                (m.start, lag): decide(
                    m,
                    group,
                    adjusted[m.start] if case in (1, 3) else m.neutral[group],
                    case in (2, 3),
                    phase,
                    lag,
                )
                for m in stages
                for lag in (1, 2)
            }
            for trial, fee in enumerate(FEES):
                lag = 2 if trial == 2 else 1
                for c, cap in enumerate(BUDGETS):
                    eq = 10000.0
                    lower = eq
                    segments = []
                    pieces = Counter()
                    gross = commission = funding = turnover = concentration = 0.0
                    fills = 0
                    key = [year, int(removed), group, number, phase, cap, LABELS[trial]]
                    for m in stages:
                        path, run, effects, weight, worst = replay(
                            m,
                            m.initial + phase,
                            targets[m.start, lag],
                            eq,
                            np.inf if c else 10000.0,
                            fee,
                            lag,
                        )
                        lower = min(lower, worst)
                        segments.append(path)
                        eq += float(path.sum())
                        pieces.update(effects)
                        commission += run[2]
                        funding += run[3]
                        fills += run[4]
                        turnover += run[5]
                        gross += run[7]
                        concentration += weight
                        monthly.append([*key, m.start, path.sum(), run[2], run[3], run[7] / len(path), eq])
                    pnl = np.concatenate(segments)
                    nav = 10000.0 + np.r_[0.0, pnl.cumsum()]
                    drawdown = (1.0 - nav / np.maximum.accumulate(nav)).max()
                    assert (
                        len(pnl) == n
                        and abs(nav[-1] - eq) < 1e-6
                        and abs(sum(pieces.values()) - pnl.sum()) < 1e-6
                    )
                    dates = pnl.reshape(-1, 24).sum(1)
                    curves[case, phase, c, trial] = dates
                    leader = max(pieces, key=pieces.get)
                    summary.append(
                        [
                            *key,
                            n,
                            pnl.mean(),
                            drawdown,
                            commission / n,
                            funding / n,
                            fills,
                            turnover / n,
                            gross / n,
                            concentration / n,
                            leader,
                            pieces[leader] / n,
                            np.sort(dates)[:-3].sum() / n,
                            lower,
                        ]
                    )
                    if trial == 0:
                        contracts.extend([*key, coin, x] for coin, x in sorted(pieces.items()))
    suffix = f"{year}-{int(removed)}-{NAMES.index(group)}"
    print(suffix, len(summary), min(r[-1] for r in summary), flush=True)
    return summary, contracts, monthly, suffix, curves


def check(table):
    with (ROOT / "entry-annual.csv").open(encoding="utf-8-sig") as f:
        controls = {
            (int(y), name, cap, int(phase)): float(r[1])
            for name, y, cap, phase, tier, *r in list(csv.reader(f))[1:]
            if y.isdigit() and tier == "常规"
        }
    with (ROOT / "yearless3.csv").open(encoding="utf-8-sig") as f:
        removed = {(r[0], r[1], int(r[2])): float(r[6]) for r in list(csv.reader(f))[1:] if int(r[3]) == 0}
    tally = 0
    for r in table:
        year, omit, group, method, phase, cap, tier = r[:7]
        if method != HEADS[0] or tier != LABELS[0]:
            continue
        expected = removed[group, cap, phase] if omit else controls[year, group, cap, phase]
        assert abs(r[8] - expected) < 1.0e-6, (r[:9], expected)
        tally += 1
    assert tally == 120


def main():
    assert digest(OUT / "plan.json") == "2b3b4e5917f93ff270f2fd82fd24813870f6ec08455880f730a3bc530659b102"
    assert digest(ROOT / "iteration/weekday/selection.csv") == STUDY["choices"]
    jobs = [
        (year, omit, k)
        for year, omit in ([(y, False) for y in range(2023, 2027)] + [(2026, True)])
        for k in NAMES
    ]
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        data = list(pool.map(analyze, jobs))
    rows, coins, monthly = [sum((v[j] for v in data), []) for j in range(3)]
    assert len(rows) == 1440
    check(rows)
    key = ["年份", "移除LAB", "原模型", "多空处理", "启动小时", "仓位", "情景"]
    write_csv(
        OUT / "results.csv",
        [
            *key,
            "时长",
            "时均净收益",
            "最大回撤",
            "时均交易成本",
            "时均资金费支出",
            "成交次数",
            "时均换手",
            "持仓",
            "平均权重平方和",
            "首位",
            "首位时均贡献",
            "最高三日归零时均",
            "最低不利估值",
        ],
        rows,
    )
    write_csv(OUT / "coins.csv", [*key, "合约", "贡献"], coins)
    write_csv(
        OUT / "months.csv",
        [*key, "开始", "净收益", "交易成本", "资金费支出", "平均持仓", "月末净值"],
        monthly,
    )
    np.savez_compressed(OUT / "days.npz", **{v[3]: v[4] for v in data})
    frozen(
        OUT / "proof.json",
        {
            p.name: digest(p)
            for p in [OUT / "results.csv", OUT / "months.csv", OUT / "coins.csv", OUT / "days.npz"]
        },
    )
    print(len(rows), len(coins), len(monthly), min(r[-1] for r in rows))


if __name__ == "__main__":
    main()
