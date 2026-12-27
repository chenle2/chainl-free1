from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import re

import numpy as np
from sim.rate_audit import write_csv
from live_confirmation import BASES, PRIMARY, PREFIX, ROOT as HOME
from statistics_report import resamples

HOURS = 8592
CASES = {(i, lag) for i in range(6) for lag in (0, 60, 180)}
STAGES = {"yentry": "分批组合", "ykeep": "持仓与账户差异", "ycrowd": "全体账户逆向"}


def parse(stage, tag, part):
    file = HOME / (stage + "-" + tag + part + ".csv")
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.reader(f))[1:]


def calibrate(stage, rows):
    is_main = stage == "yentry"
    tallies = defaultdict(Counter)
    totals = Counter()
    for r in rows:
        if is_main:
            key = (r[0], r[1], int(r[2]), int(r[3]))
            tallies[key][r[4]] += int(r[5])
        else:
            key = (r[1], "固定", int(r[2]), int(r[3]))
            for name, quantity in zip(("book", "tape", "extended", "estimated", "expired"), r[4:]):
                tallies[key][name] += int(quantity)
            if int(r[-1]):
                assert r[0] == "2026-06" and int(r[-1]) == 1
    for counts in tallies.values():
        totals.update(counts)
    return tallies, totals


def descriptions(stage, name):
    if stage == "yentry":
        base = name.removeprefix(PREFIX)
        if base not in BASES:
            raise ValueError(name)
        return ("分批动量" if base == PRIMARY else "动量与相对收益调仓"), (
            "原规则" if name == base else "入选复核"
        )
    return STAGES[stage], "原规则" if name == "标准" else "持仓优先 0.25 个标准差"


def inspect(tag):
    data = defaultdict(dict)
    coverage = []
    records = {}
    raw = Counter()
    for stage in STAGES:
        core = stage == "yentry"
        expected = 144 if core else 36
        ledger = parse(stage, tag, "")
        samples = parse(stage, tag, "-source" if core else "-sources")
        assert len(ledger) == expected
        fill, totals = calibrate(stage, samples)
        assert len(fill) == len(ledger)
        raw.update(totals)
        for r in ledger:
            name, budget = (r[0], r[1]) if core else (r[1], "固定")
            offset, lag, seconds = map(int, r[2:5])
            hours = float(r[5])
            assert hours == HOURS and seconds in (300, 900) and (offset, lag) in CASES
            if core:
                estimate, rate, drawdown, net, fee, funding, count, absent = map(float, r[6:14])
                positive = float(r[15])
                trimmed = float(r[16])
                gross = float(r[17])
            else:
                assert r[0] == "2026-01-01T00:00:00Z"
                net, count, absent, fee, funding, size, drawdown, estimate, rate = map(float, r[7:16])
                np.testing.assert_allclose(estimate * hours, float(r[6]), atol=1.0e-6)
                positive, trimmed, gross = None, None, size / hours
            np.testing.assert_allclose(rate * HOURS, net, atol=1.0e-6)
            case = name, budget, offset, lag
            posted = fill[case]
            assert sum(posted.values()) == count and posted["estimated"] == absent
            title, rule = descriptions(stage, name)
            measure = (title, rule, budget)
            assert (offset, lag) not in data[measure]
            data[measure][offset, lag] = dict(
                estimate=estimate,
                rate=rate,
                risk=drawdown,
                fee=fee / HOURS,
                funding=funding / HOURS,
                average=gross,
                positive=positive,
                trimmed=trimmed,
                origin=name,
            )
            coverage.append(
                [
                    *measure,
                    offset,
                    lag,
                    seconds,
                    int(count),
                    *[posted[x] for x in ("book", "tape", "extended", "estimated", "expired")],
                ]
            )
            if core:
                records[case] = r
    print("audit", len(coverage), sum(raw.values()), dict(raw), flush=True)
    assert len(data) == 12 and all(set(positions) == CASES for positions in data.values())
    return data, coverage, records, raw


def overview(samples):
    output = []
    pairs = []
    for (title, rule, cap), scenarios in samples.items():
        normal = samples[title, "原规则", cap]

        def array(source, key, delay):
            return np.array([source[i, delay][key] for i in range(6)])

        immediate = array(scenarios, "rate", 0)
        for lag in (0, 60, 180):
            gain = array(scenarios, "rate", lag) - array(normal, "rate", lag)
            fee = array(scenarios, "fee", lag) - array(normal, "fee", lag)
            funding = array(scenarios, "funding", lag) - array(normal, "funding", lag)
            pairs.append(
                [
                    title,
                    rule,
                    cap,
                    lag,
                    gain.mean(),
                    np.median(gain),
                    gain.min(),
                    gain.max(),
                    int(sum(gain > 1.0e-8)),
                    fee.mean(),
                    funding.mean(),
                    gain.mean() + fee.mean() + funding.mean(),
                ]
            )
        trade_mean = array(scenarios, "fee", 0).mean()
        carry_mean = array(scenarios, "funding", 0).mean()
        money = array(scenarios, "average", 0).mean()
        output.append(
            [
                title,
                rule,
                cap,
                "年初" if scenarios[0, 0]["positive"] is not None else "逐月",
                HOURS,
                6,
                array(scenarios, "estimate", 0).mean(),
                immediate.mean(),
                immediate[0],
                immediate.min(),
                immediate.max(),
                array(scenarios, "rate", 60).mean(),
                array(scenarios, "rate", 180).mean(),
                int(sum(immediate > 0)),
                array(scenarios, "risk", 0).max(),
                money,
                immediate.mean() * 10000 / money,
                trade_mean,
                carry_mean,
                immediate.mean() + trade_mean + carry_mean,
            ]
        )
    return output, pairs


def causal_days(tag, checks):
    arrays = defaultdict(dict)
    coins = defaultdict(dict)
    for r in parse("yentry", tag, "-days"):
        key = r[0], r[1], int(r[2]), int(r[3])
        assert r[4] not in arrays[key]
        arrays[key][r[4]] = np.array(r[5:], float)
    for r in parse("yentry", tag, "-coins"):
        key = r[0], r[1], int(r[2]), int(r[3])
        assert r[4] not in coins[key]
        coins[key][r[4]] = float(r[5])
    for key, record in checks.items():
        assert len(arrays[key]) == 358
        sample = np.stack([arrays[key][d] for d in sorted(arrays[key])])
        assert np.isclose(sample[:, 0].sum(), float(record[9]), atol=1.0e-6)
        assert np.isclose(sample[:, 3].sum(), float(record[11]), atol=1.0e-6)
        assert np.isclose(sum(coins[key].values()), float(record[9]), atol=1.0e-6)
        arrays[key] = sample[:, 0]
    windows = [resamples(358, 8000, size) for size in (7, 28)]
    output = []
    for name in BASES:
        for budget in ("固定", "复投"):
            for lag in (0, 60, 180):
                diffs = np.stack(
                    [arrays[PREFIX + name, budget, i, lag] - arrays[name, budget, i, lag] for i in range(6)]
                )
                average = diffs.mean(0)
                brackets = [v for w in windows for v in np.quantile(w @ (average / 24), (0.025, 0.975))]
                discarded = [np.sort(average)[:-k].sum() / HOURS for k in (1, 3, 7)]
                stamp = np.datetime64("2026-01-01") + np.timedelta64(int(average.argmax()), "D")
                output.append(
                    [
                        descriptions("yentry", name)[0],
                        budget,
                        lag,
                        average.sum() / HOURS,
                        *brackets,
                        *discarded,
                        int(sum(average > 1.0e-8)),
                        int(sum(average < -1.0e-8)),
                        str(stamp),
                        average.max(),
                        average.min(),
                    ]
                )
    return output


def main(tag, publish):
    if not re.fullmatch("[a-z0-9-]+", tag):
        raise ValueError(tag)
    details, proof, checks, totals = inspect(tag)
    if not publish:
        return
    if totals["estimated"]:
        raise ValueError("仍有未匹配的价格")
    stats, matched = overview(details)
    days = causal_days(tag, checks)
    assert len(stats) == 12 and len(matched) == 36 and len(days) == 12
    write_csv(
        HOME / "annual-binding.csv",
        [
            "组合",
            "规则",
            "仓位方式",
            "本金重置",
            "自然小时",
            "起点数",
            "估算每小时",
            "整点回放每小时",
            "月初零时启动每小时",
            "最低每小时",
            "最高每小时",
            "延后60秒每小时",
            "延后180秒每小时",
            "盈利起点",
            "最差回撤 %（逐月重置取最差月）",
            "平均名义持仓",
            "每一万持仓每小时",
            "每小时成交成本",
            "每小时资金费支出",
            "每小时价格毛收益",
        ],
        stats,
    )
    write_csv(
        HOME / "annual-pair.csv",
        [
            "组合",
            "规则",
            "仓位方式",
            "延迟",
            "调整净增益",
            "增益中位数",
            "最低增益",
            "最高增益",
            "改善起点数",
            "交易成本变化",
            "资金费支出变化",
            "价格毛收益变化",
        ],
        matched,
    )
    write_csv(
        HOME / "annual-coverage.csv",
        [
            "组合",
            "规则",
            "仓位方式",
            "启动小时",
            "延迟",
            "匹配时限秒",
            "回放笔数",
            "公开深度",
            "聚合成交",
            "延长匹配",
            "仍需估算",
            "合约到期计价",
        ],
        proof,
    )
    write_csv(
        HOME / "annual-effect.csv",
        [
            "组合",
            "仓位",
            "成交延迟",
            "每小时净增益",
            "七天区块下限",
            "七天区块上限",
            "28天区块下限",
            "28天区块上限",
            "剔除最高日增益后",
            "剔除前三日增益后",
            "剔除前七日增益后",
            "正增益日",
            "负增益日",
            "最高增益日期",
            "最高增益额",
            "最低增益额",
        ],
        days,
    )
    print("published", len(stats), len(matched), len(days), len(proof))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--publish", action="store_true")
    options = cli.parse_args()
    main(options.tag, options.publish)
