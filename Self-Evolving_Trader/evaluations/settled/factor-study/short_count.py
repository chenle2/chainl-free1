from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
import csv
import numpy as np

from sim.rate_audit import write_csv, estimate
from sim.rate_fit import inventory
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from assemble import ROOT
from rollover_trial import source
from weekday_check import FEES, LABELS

OUT = ROOT / "iteration/dispersion"
STUDY = read(OUT / "plan.json")
HEADS = STUDY["cases"]
NAMES = tuple(STUDY["versions"])
BUDGETS = ("固定", "复投")


def replay(month, first, target, capital, limit, fees, lag):
    v = month.view
    p = v.panel
    weights, cadence = target
    assert cadence == 6
    run, ledger = inventory(v, weights, first, 6, capital, limit, fees, lag, 0.005, 0.0025, 0.25)
    phase = first - month.initial
    balances = ledger[:, 2:]
    prev = np.vstack([np.zeros_like(balances[:1]), balances[:-1]])
    op = p.open[first:]
    cl = p.close[first:]
    pnl = np.r_[np.zeros(phase), run[0]]
    failure = month.stop_index(phase, capital, pnl, ledger)
    assert failure == len(pnl) and run[6] <= 1.0001
    worst = ledger[:, 0] + np.sum(balances * np.where(balances < 0, p.high[first:], p.low[first:]), 1)
    floor = float(worst.min())
    slots = np.arange(first, len(p.time)) - 1 - lag
    cash = balances * (cl - op) + prev * (op - p.close[first - 1 : -1] - p.funding[first:])
    ticks = np.broadcast_to(p.ticks, p.open.shape)[first:]
    flow = abs(balances - prev) * op
    cost = dict(spread=fees.spread, slippage=fees.slippage, commission=fees.commission)
    fx = estimate(flow, op, v.volume[slots], ticks, cost) + 0.002 * flow * (~v.live[first:])
    charge = estimate(abs(balances) * cl, cl, v.volume[slots], ticks, cost)
    increment = charge - np.vstack([np.zeros_like(charge[:1]), charge[:-1]])
    net = cash - fx - increment
    np.testing.assert_allclose(net.sum(1), run[0], atol=1.0e-6, rtol=0.0)
    np.testing.assert_allclose(fx.sum() + charge[-1].sum(), run[2], atol=1.0e-6, rtol=0.0)
    by_coin = dict(zip(p.symbols, net.sum(0)))
    gross = abs(balances) * cl
    relative = gross / np.maximum(1e-9, gross.sum(1, keepdims=True))
    concentration = np.sum(relative**2)
    return pnl, run, by_coin, concentration, floor


def analyze(job):
    year, removed, group = job
    _, _, months, _, a, b = source(year, removed, group)
    summary = []
    contracts = []
    monthly = []
    n = (b - a) // 3600
    curves = np.zeros((3, 6, 2, 3, n // 24))
    for case, number in enumerate(HEADS):
        stages = []
        for m in months:
            cycle = m.models[group]["market_cycle"]
            assert m.alternative[group].count == 4 and cycle["entry_confirmation"] and cycle["count"] == 4
            rules = dict(m.models[group], market_cycle=dict(cycle, count=number))
            stages.append(
                replace(
                    m, models={group: rules}, alternative={group: replace(m.alternative[group], count=number)}
                )
            )
        for phase in STUDY["phases"]:
            targets = {(m.start, lag): m.plan(group, phase, lag) for m in stages for lag in (1, 2)}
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
        if method != 4 or tier != LABELS[0]:
            continue
        expected = removed[group, cap, phase] if omit else controls[year, group, cap, phase]
        assert abs(r[8] - expected) < 1.0e-6, (r[:9], expected)
        tally += 1
    assert tally == 144


def main():
    assert digest(OUT / "plan.json") == "4ee0bc7f29f0d61dff7aadff40a881d0d26e8c5e525615b0c9ba725c7817f956"
    jobs = [
        (year, omit, k)
        for year, omit in ([(y, False) for y in range(2022, 2027)] + [(2026, True)])
        for k in NAMES
    ]
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        data = list(pool.map(analyze, jobs))
    rows, coins, monthly = [sum((v[j] for v in data), []) for j in range(3)]
    assert len(rows) == 1296
    check(rows)
    key = ["年份", "移除LAB", "原模型", "名额", "启动小时", "仓位", "情景"]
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
