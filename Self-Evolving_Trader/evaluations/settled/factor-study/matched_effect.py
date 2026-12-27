from __future__ import annotations

import csv
from collections import defaultdict, Counter
import math
import numpy as np
from sim.rate_audit import write_csv
from statistics_report import resamples
from live_confirmation import ROOT, BASES, PREFIX


def data(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig") as stream:
        return list(csv.reader(stream))[1:]


def main():
    original = {tuple(r[:4]): r[4:] for r in data("entry-review5")}
    full = {tuple(r[:4]): r[4:] for r in data("entry-audited")}
    assert len(original) == len(full) == 144 and original == full
    timeline = defaultdict(dict)
    assets = defaultdict(dict)
    prices = defaultdict(list)
    for row in data("matched-entry-days"):
        slot = timeline[tuple(row[:4])]
        assert row[4] not in slot
        slot[row[4]] = np.asarray(row[5:], float)
    for row in data("matched-entry-coins"):
        slot = assets[tuple(row[:4])]
        assert row[4] not in slot
        slot[row[4]] = float(row[5])
    for row in data("matched-entry-source"):
        prices[tuple(row[:4])].append(row[4:])
    sources = Counter()
    for key, raw in full.items():
        verify = sum(int(x[1]) for x in prices[key])
        assert len(timeline[key]) == 85 and verify == int(raw[8]) and int(raw[9]) == 0
        assert abs(sum(float(x[3]) for x in prices[key]) - float(raw[6])) < 1.0e-6
        for origin, count, qty, cost in prices[key]:
            sources[origin] += int(count)
        by_day = timeline[key]
        series = np.stack([by_day[d] for d in sorted(by_day)])
        assert np.isclose(series[:, 0].sum(), float(raw[5]), atol=1.0e-6)
        assert np.isclose(sum(assets[key].values()), float(raw[5]), atol=1.0e-6)
        assert np.isclose(series[:, 1].mean(), float(raw[13]), atol=1.0e-6)
        assert np.isclose(series[:, 3].sum(), float(raw[7]), atol=1.0e-6)
        timeline[key] = series
    assert not {"estimated", "expired"}.intersection(sources)
    contrasts = []
    ablations = []
    matrix = [resamples(85, 10000, block) for block in (7, 14)]

    def paths(model, cap, delay):
        return np.stack([timeline[model, cap, str(phase), str(delay)] for phase in range(6)])

    def amounts(model, cap, delay):
        total = defaultdict(float)
        for phase in range(6):
            for sym, result in assets[model, cap, str(phase), str(delay)].items():
                total[sym] += result / 6
        return total

    for model in BASES:
        candidate = PREFIX + model
        label = "分批动量" if model == BASES[0] else "动量与相对收益调仓"
        for cap in ("固定", "复投"):
            for lag in (0, 60, 180):
                before = paths(model, cap, lag)
                after = paths(candidate, cap, lag)
                primary = before[:, :, 0]
                changed = after[:, :, 0]
                gap = changed - primary
                lift = gap.sum(axis=1) / 2040
                one = gap.mean(axis=0) / 24
                diffeq = after[:, :, 1].mean() - before[:, :, 1].mean()
                charge = (after[:, :, 3] - before[:, :, 3]).mean() / 24.0
                fee = [
                    np.mean([float(full[k, cap, str(i), str(lag)][6]) for i in range(6)]) / 2040
                    for k in (model, candidate)
                ]
                fee_effect = fee[1] - fee[0]
                gross = one.mean() + charge + fee_effect
                bounds = []
                for samples in matrix:
                    bounds.extend(np.quantile(samples @ one, [0.025, 0.975]))
                base = amounts(model, cap, lag)
                trial = amounts(candidate, cap, lag)
                diff = {key: trial[key] - base[key] for key in sorted(set(base) | set(trial))}
                assert math.isclose(sum(diff.values()), one.sum() * 24, abs_tol=1.0e-6)
                winners = sorted(diff, key=diff.get, reverse=True)
                for symbol in winners:
                    ablations.append(
                        [
                            label,
                            cap,
                            lag,
                            symbol,
                            base[symbol],
                            trial[symbol],
                            diff[symbol],
                            diff[symbol] / 2040,
                        ]
                    )
                daily = np.sort(one)
                skip = [daily[:-n].sum() / len(one) for n in (1, 3, 7)]
                strongest = np.datetime64("2026-10-01") + np.timedelta64(int(one.argmax()), "D")
                contrasts.append(
                    [
                        label,
                        cap,
                        lag,
                        primary.mean() / 24.0,
                        changed.mean() / 24.0,
                        np.mean(lift),
                        np.min(lift),
                        np.max(lift),
                        sum(lift > 1.0e-8),
                        sum(one > 1.0e-8),
                        *bounds,
                        fee_effect,
                        charge,
                        gross,
                        diffeq,
                        str(strongest),
                        one.max() * 24,
                        *skip,
                        winners[0],
                        diff[winners[0]],
                        sum(diff[sym] for sym in winners[1:]) / 2040,
                        sum(diff[sym] for sym in winners[3:]) / 2040,
                    ]
                )
    write_csv(
        ROOT / "entry-realized-effect.csv",
        [
            "模型",
            "仓位上限",
            "成交延迟秒数",
            "原规则每小时",
            "复核每小时",
            "配对平均每小时增益",
            "最差起点净增益",
            "最佳起点净增益",
            "跑赢原版起点数",
            "平均增益为正日数",
            "7天区块重采样下限",
            "7天区块重采样上限",
            "14天区块重采样下限",
            "14天区块重采样上限",
            "每小时成本增量",
            "每小时资金费支出增量",
            "每小时毛增益",
            "平均名义持仓增量",
            "增益最高日期",
            "最高日平均增益",
            "剔除最高日增益后每小时",
            "剔除前三日增益后每小时",
            "剔除前七日增益后每小时",
            "最大增益合约",
            "最高合约增益",
            "扣去最大增益合约后每小时",
            "扣去前三合约后每小时",
        ],
        contrasts,
    )
    write_csv(
        ROOT / "entry-effects-by-coin.csv",
        [
            "模型",
            "仓位上限",
            "延迟秒数",
            "标的",
            "原规则平均净收益",
            "复核平均净收益",
            "平均增益",
            "平均每小时增益",
        ],
        ablations,
    )
    print("matched", len(full), len(contrasts), len(ablations), dict(sources))


if __name__ == "__main__":
    main()
