from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sim.rate_audit import write_csv
from statistics_report import resamples

P = Path("evaluations/settled/factor-study")
names = ("标准", "保留一位", "保留两位", "保留三位", "两轮评分", "偏移0.1", "偏移0.25")
periods = (6, 12, 24)


def read_data():
    with (P / "retention-months.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))[1:]
    cases = {(r[0], r[1], int(r[2]), int(r[3]), r[4]): np.array(r[5:], float) for r in rows}
    months = sorted(set(r[0] for r in rows))
    d = [(n, s, k) for n in names for s in periods for k in range(s)]
    returns = {}
    for m in months:
        with np.load(P / "retention-days" / (m + ".npz"), allow_pickle=False) as src:
            trials = src["days"]
            assert len(trials) == len(d)
            for key, t in zip(d, trials):
                returns[(m,) + key] = t
    return cases, months, returns


def report():
    cases, months, days = read_data()
    windows = [
        ("形成期", "2023-01", "2026-01"),
        ("2026", "2026-01", "2027-01"),
        ("近85天", "2026-10", "2027-01"),
    ]
    windows.extend([(str(y), str(y) + "-01", str(y + 1) + "-01") for y in (2023, 2024, 2025)])
    results = []
    sim = {}
    for label, left, right in windows:
        keys = [m for m in months if left <= m < right]
        for span in periods:

            def vector(n, tier):
                return np.stack([np.stack([cases[m, n, span, k, tier] for m in keys]) for k in range(span)])

            def averages(n):
                return (
                    np.mean(
                        [np.concatenate([days[m, n, span, k] for m in keys]) for k in range(span)], axis=0
                    )
                    / 24.0
                )

            original = vector(names[0], "正常")
            reference = averages(names[0])
            phase_hours = original[:, :, 0].sum(1)
            hours = phase_hours[0]
            assert (phase_hours == hours).all()
            if len(reference) not in sim:
                sim[len(reference)] = resamples(len(reference), 3000, 7)
            for name in names:
                normal = vector(name, "正常")
                rates = normal[:, :, 1].sum(1) / hours
                base = original[:, :, 1].sum(1) / hours
                diff = rates - base
                daily = averages(name) - reference
                np.testing.assert_allclose(diff.mean(), daily.mean(), atol=1.0e-9)
                intervals = np.quantile(sim[len(reference)] @ daily, [0.025, 0.975])
                stressed = []
                for tier in ("增加成本", "信号延迟"):
                    changed = vector(name, tier)
                    before = vector(names[0], tier)
                    stressed.extend(
                        [
                            changed[:, :, 1].mean(0).sum() / hours,
                            (changed[:, :, 1] - before[:, :, 1]).mean(0).sum() / hours,
                        ]
                    )
                turnover = normal[:, :, 6].mean(0).sum() / hours
                cost = normal[:, :, 3].mean(0).sum() / hours
                funding = normal[:, :, 4].mean(0).sum() / hours
                delta_cost = (normal[:, :, 3] - original[:, :, 3]).mean(0).sum() / hours
                delta_funding = (normal[:, :, 4] - original[:, :, 4]).mean(0).sum() / hours
                results.append(
                    [
                        name,
                        label,
                        span,
                        len(keys),
                        int(hours),
                        np.mean(rates),
                        np.mean(diff),
                        np.median(diff),
                        sum(diff > 1.0e-8),
                        rates.min(),
                        rates.max(),
                        *intervals,
                        *stressed,
                        cost,
                        delta_cost,
                        funding,
                        delta_funding,
                        turnover,
                        np.mean(diff) + delta_cost + delta_funding,
                        normal[:, :, 2].max(),
                        int((normal[:, :, 1].mean(0) > 0).sum()),
                        (daily.sum() - np.sort(daily)[-3:].sum()) / len(daily),
                    ]
                )
    write_csv(
        P / "retention-summary.csv",
        [
            "调仓规则",
            "时期",
            "调仓周期",
            "独立月数",
            "小时数",
            "平均每小时净收益",
            "平均增量",
            "配对增量中位数",
            "改善起点数",
            "最小每小时",
            "最大每小时",
            "增量七日区块下限",
            "增量七日区块上限",
            "提高成本后每小时",
            "提高成本后增量",
            "延迟一小时每小时",
            "延迟一小时增量",
            "每小时交易成本",
            "交易成本增量",
            "每小时资金费净支出",
            "资金费净支出增量",
            "每小时调仓额",
            "毛收益增量",
            "最大月内回撤 %",
            "盈利月份数",
            "最佳三天不计增量",
        ],
        results,
    )
    print("summary", len(results))


if __name__ == "__main__":
    report()
