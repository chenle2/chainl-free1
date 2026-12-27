from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from sim.rate_audit import write_csv
from statistics_report import resamples

ROOT = Path("evaluations/settled/factor-study")
HORIZONS = (6, 12, 24)
CANDIDATES = ("标准", "保留一位", "保留两位", "保留三位", "两轮评分", "偏移0.1", "偏移0.25")
LABELS = ("持仓与账户差异", "持仓与账户差异并保留", "全体账户逆向", "全体账户逆向并保留")
EFFECTS = {
    "逆向信号较原比值": (-1.0, 0.0, 1.0, 0.0),
    "原比值加持仓优先": (-1.0, 1.0, 0.0, 0.0),
    "逆向信号加持仓优先": (0.0, 0.0, -1.0, 1.0),
    "信号与换仓同时改变": (-1.0, 0.0, 0.0, 1.0),
    "两项改变的交互效应": (1.0, -1.0, -1.0, 1.0),
}


def read(scope):
    combos = [(name, n, phase) for name in CANDIDATES for n in HORIZONS for phase in range(n)]
    data = {}
    with (ROOT / f"{scope}-months.csv").open(encoding="utf-8-sig") as f:
        expected = {
            (r[0], r[1], int(r[3])): np.asarray(r[5:], float)
            for r in list(csv.reader(f))[1:]
            if r[2] == "6" and r[4] == "正常"
        }
    for file in sorted((ROOT / f"{scope}-days").glob("*.npz")):
        month = file.stem
        with np.load(file, allow_pickle=False) as source:
            matrix = source["days"]
        for rule in ("标准", "偏移0.25"):
            samples = np.stack([matrix[combos.index((rule, 6, phase))] for phase in range(6)])
            prior = np.stack([expected[month, rule, phase] for phase in range(6)])
            np.testing.assert_allclose(samples.sum(1), prior[:, 1], atol=1.0e-7)
            data[month, rule] = samples, prior[:, 3:5]
    return data


def main():
    ratio = read("retention")
    global_only = read("crowd")
    all_rows = []
    measures = []
    history = sorted(set(k for k, r in ratio))
    assert len(history) == 48
    for period, left, right in (
        ("2023 至 2025", "2023-01", "2026-01"),
        ("2026至12月24日", "2026-01", "2027-01"),
        ("最近85天", "2026-10", "2027-01"),
    ):
        cohort = [month for month in history if left <= month < right]
        paths = []
        costs = []
        for table in (ratio, global_only):
            for rule in ("标准", "偏移0.25"):
                streams, bills = zip(*(table[mo, rule] for mo in cohort))
                paths.append(np.concatenate(streams, axis=1))
                costs.append(np.stack(bills, axis=0).sum(axis=0))
        gains = np.stack(paths)
        n = gains.shape[-1]
        hours = n * 24
        trials = gains.sum(2) / hours
        moments = gains.mean(1) / 24
        friction = np.stack(costs).mean(1) / hours
        draws = [resamples(n, 5000, block) for block in (7, 28)]
        for k, model in enumerate(LABELS):
            average = moments[k].mean()
            contribution = friction[k]
            z = trials[k]
            measures.append(
                [
                    period,
                    model,
                    hours,
                    average,
                    float(z.min()),
                    float(z.max()),
                    sum(z > 0),
                    average + contribution.sum(),
                    *contribution,
                    sum(moments[k] > 0),
                    n,
                    (moments[k].sum() - np.sort(moments[k])[-3:].sum()) / n,
                ]
            )
        for description, weights in EFFECTS.items():
            coeff = np.asarray(weights)
            deltas = coeff @ moments
            fees, carry = coeff @ friction
            percentiles = []
            for sample in draws:
                percentiles.extend(np.quantile(sample @ deltas, (0.025, 0.975)))
            all_rows.append(
                [
                    period,
                    description,
                    hours,
                    deltas.mean(),
                    fees,
                    carry,
                    deltas.mean() + fees + carry,
                    *percentiles,
                    sum((coeff @ trials) > 1.0e-8),
                    sum(deltas > 1.0e-8),
                    n,
                    (deltas.sum() - np.sort(deltas)[-3:].sum()) / n,
                ]
            )
    write_csv(
        ROOT / "paired-estimates.csv",
        [
            "时段",
            "策略",
            "自然小时",
            "净收益每小时",
            "最差起点",
            "最佳起点",
            "盈利起点数",
            "价格毛收益每小时",
            "手续费和滑点每小时",
            "资金费净支出每小时",
            "平均净收益为正日数",
            "自然日数",
            "最佳三日归零每小时",
        ],
        measures,
    )
    write_csv(
        ROOT / "paired-contributions.csv",
        [
            "时段",
            "调整因素",
            "自然小时",
            "净增益每小时",
            "手续费和滑点增量",
            "资金费净支出增量",
            "价格毛增益每小时",
            "7天区块重采样下限",
            "7天区块重采样上限",
            "28天区块重采样下限",
            "28天区块重采样上限",
            "改善起点数",
            "增益为正的日数",
            "总日数",
            "最高增益三日归零后平均增益",
        ],
        all_rows,
    )
    print("pairs", len(measures), len(all_rows))


if __name__ == "__main__":
    main()
