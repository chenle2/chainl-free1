from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from numba import njit
from weekday_check import sample_month, FOLDER, timestamp, month_edges, FEES, LABELS, write_csv
from conflicting_inputs import choices
from sim.adaptive import normalized
from weekday_protection import CHOICES, execute

TYPES = ("原规则", "原持仓增加0.25个标准差", "复核新增空头", "复核新增多空")
NAMES = ("仅动量与资金费", "方向冲突停用")


@njit(cache=True)
def prior_weight(score, obs, mode):
    out = np.zeros_like(score)
    previous = -1
    m = score.shape[1]
    used = np.empty(m, np.bool_)
    for t in obs:
        used[:] = False
        for side in (-1, 1):
            for _ in range(2):
                best = -1
                level = -np.inf
                for j in range(m):
                    if used[j]:
                        continue
                    current = score[t, j] * side
                    if previous >= 0:
                        holding = out[previous, j] * side > 0
                        if mode == 1 and holding:
                            current += 0.25
                        if not holding and (mode == 3 or mode == 2 and side < 0):
                            current = min(current, side * score[previous, j])
                    if current > level or (level == current and side * j > side * best):
                        best = j
                        level = current
                if best < 0:
                    raise ValueError("排名缺少候选")
                out[t, best] = 0.25 * side
                used[best] = True
        previous = t
    return out


def run(bounds):
    tag, market, raw = sample_month(bounds)
    names = {k: normalized(s) for k, s in choices(market.view) if k in NAMES}
    assert len(names) == 2
    sample = []
    hours = bounds[1] // 3600 - bounds[0] // 3600
    value = np.zeros((2, 4, hours // 24))
    for phase in range(48):
        first = market.initial + phase
        dates = market.view.panel.time[first:]
        weak = CHOICES[tag, phase][1]
        on = (np.arange(len(dates)) % 48 == 0) & ((dates // 86400 + 3) % 7 != weak)
        on[0] = True
        for slot, (name, score) in enumerate(names.items()):
            for lag in (1, 2):
                schedule = first - 1 - lag + np.nonzero(on)[0]
                for mode, rule in enumerate(TYPES):
                    order = prior_weight(score, schedule, mode)
                    baseline = order[schedule]
                    if mode == 0 and slot == 0:
                        np.testing.assert_array_equal(order[schedule], raw[schedule])
                    assert (np.abs(baseline).sum(1) == 1.0).all() and (baseline.sum(1) == 0.0).all()
                    turnover = np.abs(baseline[1:] - baseline[:-1]).sum() / 2.0
                    for s in (0, 1) if lag == 1 else (2,):
                        stats, pnl, log = execute(market, order, first, lag, on, 10000.0, FEES[s], 10000.0)
                        assert len(pnl) == hours and np.isfinite(pnl).all()
                        sample.append(
                            [
                                tag,
                                phase,
                                name,
                                rule,
                                LABELS[s],
                                hours,
                                len(schedule),
                                turnover,
                                *stats.tolist(),
                            ]
                        )
                        if s == 0:
                            value[slot, mode] += pnl.reshape(-1, 24).sum(1) / 48.0
    print(tag, len(sample), flush=True)
    return sample, value


def evaluate(output, daily):
    calendar = sorted({r[0] for r in output})
    totals = np.zeros((48, 2, 4, 3, 48, 5))
    calendar_hours = {}
    with (FOLDER / "conflict.csv").open(encoding="utf-8-sig") as f:
        control = {
            (r[0], int(r[1]), r[2], r[3]): float(r[7]) for r in list(csv.reader(f))[1:] if r[2] in NAMES
        }
    for r in output:
        t, phase, n, m, k = r[:5]
        if m == TYPES[0]:
            assert abs(float(r[8]) - control[t, phase, n, k]) < 1.0e-6
        calendar_hours[t] = r[5]
        totals[calendar.index(t), NAMES.index(n), TYPES.index(m), LABELS.index(k), phase] = [
            r[8],
            r[9],
            r[10],
            r[11],
            r[14],
        ]
    assert len(calendar) == 48 and len(output) == 48 * 2 * 4 * 3 * 48
    stats = []
    rng = np.random.default_rng(146896)
    for first, end, period in ((0, 36, "2023至2025"), (36, 48, "2026"), (0, 48, "四年")):
        z = totals[first:end]
        hours = sum(calendar_hours[t] for t in calendar[first:end])
        lo = sum(calendar_hours[t] for t in calendar[:first]) // 24
        series = daily[:, :, lo : lo + hours // 24]
        np.testing.assert_allclose(z[:, :, :, 0, :, 0].sum((0, 3)) / 48, series.sum(2), atol=1e-6)
        further = series[:, 1:] - series[:, :1]
        n = hours // 24
        index = (rng.integers(n, size=(5000, (n + 27) // 28, 1)) + np.arange(28)) % n
        blocks = np.stack([np.bincount(row, minlength=n) for row in index.reshape(5000, -1)[:, :n]])
        delta = further.reshape(6, n)
        resamples = (blocks @ delta.T) / hours
        sigma = np.maximum(resamples.std(0), 1e-10)
        rates = delta.sum(1) / hours
        standard = np.max((resamples - rates) / sigma, axis=1)
        for i, basis in enumerate(NAMES):
            for j, method in enumerate(TYPES[1:], 1):
                cold = z[:, i, 0]
                warm = z[:, i, j]
                diff = warm - cold
                idx = 3 * i + j - 1
                norms = diff[:, :, :, 0].sum((0, 2)) / hours / 48
                assert abs(norms[0] - rates[idx]) < 1e-6
                low, high = np.quantile(resamples[:, idx], [0.025, 0.975])
                p = (1 + (standard >= rates[idx] / sigma[idx]).sum()) / 5001
                amount = warm[:, 0, :, 0].sum() / 48 / hours
                stress = warm[:, 0, :, 1].max() - cold[:, 0, :, 1].max()
                stats.append(
                    [
                        period,
                        basis,
                        method,
                        hours,
                        amount - norms[0],
                        amount,
                        *norms.tolist(),
                        low,
                        high,
                        p,
                        int((diff[:, 0, :, 0].sum(0) > 0).sum()),
                        int((diff[:, 0, :, 0].mean(1) > 0).sum()),
                        warm[:, 0, :, 1].max(),
                        stress,
                        diff[:, 0, :, 2].sum() / 48 / hours,
                        diff[:, 0, :, 3].sum() / 48 / hours,
                        int((warm[:, :, :, 4] >= 0).sum()),
                        np.sort(delta[idx])[:-3].sum() / hours,
                    ]
                )
    return stats


def main():
    rows = month_edges(timestamp("2023-01-01"), timestamp("2026-12-25"))
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        values = list(pool.map(run, rows))
    all_rows = sum([r[0] for r in values], [])
    combined = evaluate(all_rows, np.concatenate([r[1] for r in values], 2))
    write_csv(
        FOLDER / "transfer.csv",
        [
            "月份",
            "起点",
            "因子",
            "处理",
            "情景",
            "小时",
            "调仓日",
            "单边目标换手",
            "净收益",
            "回撤",
            "费用",
            "资金费",
            "订单数",
            "名义敞口",
            "耗尽",
            "最不利估值",
            "亏损",
            "盈利",
        ],
        all_rows,
    )
    write_csv(
        FOLDER / "transfer-summary.csv",
        [
            "期间",
            "因子",
            "处理",
            "小时数",
            "每小时基线",
            "每小时变化后",
            "每小时增量",
            "加成本增量",
            "滞后增量",
            "28日块下界",
            "上界",
            "六组校正",
            "获益起点",
            "获益月份",
            "最差月回撤",
            "回撤变化",
            "成本变化",
            "资金费变化",
            "耗尽",
            "最高三日归零后",
        ],
        combined,
    )
    print(len(all_rows), len(combined))


if __name__ == "__main__":
    main()
