from __future__ import annotations
import csv, sqlite3
from contextlib import closing
import numpy as np
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from assemble import ROOT, ARCHIVE
from neutral_transfer import variation, source, STUDY, NAMES, BUDGETS
from sim.adaptive import normalized
from sim.net_rate import weights
from sim.signals import ema, volatility, changes
from sim.position_signals import load
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.basket import utc
from participants import relative
from short_count import replay
from weekday_check import FEES, LABELS

HOME = ROOT / "iteration/blended/expanded"
DB = HOME / "positioning.sqlite3"
STYLES = ("原组合", "原覆盖率", "补充持仓资料")


def register():
    scope = read(HOME / "scope.json")
    assert scope["horizon"] == 288
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        inventory = list(
            conn.execute("select symbol,day,digest,coverage,error from readings order by day,symbol")
        )
    assert len(inventory) == scope["assets"] and all(x[2] or "404" in str(x[4]) for x in inventory)
    frozen(HOME / "input-receipts.json", [list(x) for x in inventory])
    print("全部资料", len(inventory), sum(bool(r[2]) for r in inventory), flush=True)


def overlay(m, name):
    v = m.view
    p = v.panel
    earlier = load(ARCHIVE, p).entries
    later = load(DB, p).entries
    common = np.isfinite(earlier) & np.isfinite(later)
    np.testing.assert_allclose(earlier[common], later[common], atol=0, rtol=0)
    inputs = np.where(np.isfinite(later), later, earlier)
    z = np.log(p.close)
    risk = volatility(changes(z, 1), 144)
    trend = changes(z, 336) / (risk * np.sqrt(336))
    carry = 0.35 * normalized(ema(-p.funding / p.open, 336))
    raw = trend + carry
    key = utc(m.start)[:7]
    outcomes = []
    count = []
    for data in (earlier, inputs):
        diff = data[:, :, 3] - data[:, :, 4]
        premium = 0.25 * relative(diff, v.live)
        rank = raw + np.where(trend * carry < 0.0, 0.0, premium)
        group = weights(rank, 1, "both", 2)
        available = (np.isfinite(diff) & v.live)[m.initial - 288 :]
        count.extend([int(available.sum()), int((available.sum(1) >= 16).sum())])
        outcomes.append(group)
    old = variation(m, name)
    np.testing.assert_array_equal(old, outcomes[0])
    np.testing.assert_array_equal(m.neutral[name], weights(raw, 1, "both", 2))
    delta = np.abs(outcomes[1] - old).sum(1) > 1.0e-8
    return (m.neutral[name], *outcomes), [
        key,
        available.size,
        *count,
        int(delta[m.initial - 288 : m.initial].sum()),
        int(delta[m.initial :].sum()),
    ]


def schedules(group, months, phase, lag, chosen, choices):
    targets = {}
    for m in months:
        neutral = choices[m.start][chosen]
        model = replace(m, neutral={group: neutral})
        targets[m.start] = model.plan(group, phase, lag)
    return targets


def run(params):
    omit, name = params
    _, _, months, _, a, b = source(2026, omit, name)
    signals = {}
    coverage = []
    for m in months:
        data, stats = overlay(m, name)
        signals[m.start] = data
        coverage.append([int(omit), name, *stats])
    output = []
    for selected, style in enumerate(STYLES):
        for phase in range(6):
            for lag in (1, 2):
                targets = schedules(name, months, phase, lag, selected, signals)
                for trial in (0, 1) if lag == 1 else (2,):
                    for k, budget in enumerate(BUDGETS):
                        nav = 10000.0
                        earnings = []
                        fees = interest = gross = 0.0
                        for m in months:
                            day, res, _, _, minimum = replay(
                                m,
                                m.initial + phase,
                                targets[m.start],
                                nav,
                                np.inf if k else 10000.0,
                                FEES[trial],
                                lag,
                            )
                            assert minimum > 0
                            earnings.append(day)
                            fees += res[2]
                            interest += res[3]
                            gross += res[7]
                            nav += float(day.sum())
                        path = np.concatenate(earnings)
                        assert len(path) == 8592
                        saved = 10000.0 + np.r_[0.0, path.cumsum()]
                        output.append(
                            [
                                int(omit),
                                name,
                                style,
                                phase,
                                budget,
                                LABELS[trial],
                                path.mean(),
                                (1 - saved / np.maximum.accumulate(saved)).max(),
                                fees / 8592,
                                interest / 8592,
                                gross / 8592,
                            ]
                        )
    print(omit, name[:10], len(output), flush=True)
    return output, coverage


def main():
    register()
    tasks = [(omit, name) for omit in (False, True) for name in NAMES]
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(run, tasks))
    rows = sum([r for r, c in results], [])
    coverage = sum([c for r, c in results], [])
    with (HOME.parent / "results.csv").open(encoding="utf-8-sig") as f:
        registered = {
            (int(r[1]), r[2], r[3], int(r[4]), r[5], r[6]): float(r[8])
            for r in list(csv.reader(f))[1:]
            if r[0] == "2026"
        }
    for r in rows:
        if r[2] in STYLES[:2]:
            k = (*r[:2], STUDY["rules"][STYLES.index(r[2])], *r[3:6])
            assert abs(registered[k] - r[6]) < 1.0e-6
    assert len(rows) == 432
    write_csv(
        HOME / "coverage.csv",
        [
            "排除LAB",
            "策略",
            "月",
            "合约小时",
            "原覆盖",
            "原有效时段",
            "新覆盖",
            "新有效时段",
            "热身期目标变化",
            "当月目标变化",
        ],
        coverage,
    )
    write_csv(
        HOME / "results.csv",
        [
            "排除LAB",
            "策略",
            "覆盖",
            "启动",
            "仓位",
            "情景",
            "每小时净收益",
            "回撤",
            "交易成本",
            "资金费支出",
            "平均持仓",
        ],
        rows,
    )
    print(len(rows), len(coverage))


if __name__ == "__main__":
    main()
