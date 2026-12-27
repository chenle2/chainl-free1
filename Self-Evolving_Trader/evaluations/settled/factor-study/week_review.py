from __future__ import annotations

from pathlib import Path
import sys, math, csv, re
from collections import defaultdict, Counter
import numpy as np
from sim.rate_audit import write_csv
from sim.group_ledger import frozen
from sim.regime_observation import digest
from sim.basket import timestamp, utc
from sim.rate_fit import month_edges

BASE = Path("evaluations/settled/factor-study/iteration/weekday/prices")
MODELS = ("按期调仓", "避开本起点弱日", "共同弱日首次保留", "持仓相对全体", "方向冲突停用")
PAIRS = ((1, 0), (2, 0), (3, 2), (4, 2), (4, 3), (4, 0))
DELAYS = (0, 60, 180)
N = 48


def records(filename):
    with filename.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        for r in reader:
            if len(r) != len(header):
                raise ValueError("字段数量不匹配")
            yield (r[0], int(r[1]), MODELS.index(r[2]), DELAYS.index(int(r[3]))), r[4:]


def verify(files):
    years = [int(f[4:8]) for f in files]
    assert years == list(range(min(years), max(years) + 1))
    a = timestamp(f"{years[0]}-01-01")
    b = min(timestamp(f"{years[-1] + 1}-01-01"), timestamp("2026-12-25"))
    windows = month_edges(a, b)
    firsts = {utc(x)[:7]: i for i, (x, y) in enumerate(windows)}
    n = (b - a) // 86400
    profit = np.full((N, len(MODELS), 3, n), np.nan)
    summary = np.full((N, len(MODELS), 3, len(windows), 8), np.nan)
    coin = defaultdict(lambda: np.zeros((N, len(MODELS), 3)))
    totals = Counter()
    proof = {}
    for f, y in zip(files, years):
        assert re.fullmatch(r"week202[456]-[a-z][0-9]+", f)
        main, sources, days, coins = [BASE / (f + k + ".csv") for k in ("", "-sources", "-daily", "-coins")]
        for path in (main, sources, days, coins):
            proof[path.name] = digest(path)
        needed = {
            (s, i, j, k)
            for s in firsts
            if s.startswith(str(y))
            for i in range(N)
            for j in range(5)
            for k in range(3)
        }
        details = {}
        for key, values in records(main):
            assert key in needed and key not in details
            month, i, j, k = key
            m = firsts[month]
            lo, hi = windows[m]
            dur = int(values[0])
            ref, net, dd, count, fee, funding = map(float, values[1:7])
            sources_used = list(map(int, values[7:12]))
            assert (
                dur * 3600 == hi - lo
                and sum(sources_used) == count
                and 0 <= dd <= 100
                and min(sources_used) >= 0
            )
            assert not values[12] or int(values[12]) < DELAYS[k] + int(values[14])
            summary[i, j, k, m] = [ref, net, dd, count, fee, funding, (hi - lo) / 3600, int(values[13])]
            totals.update(dict(zip(("盘口", "逐笔成交", "延长", "估算", "下架"), sources_used)))
            details[key] = [sources_used, 0.0, float(net)]
        assert set(details) == needed
        seen = set()
        for key, values in records(sources):
            assert key not in seen and key in needed
            assert re.fullmatch("[a-f0-9]{64}", values[0])
            assert list(map(int, values[1:])) == details[key][0]
            seen.add(key)
        assert seen == needed
        seen = set()
        for key, (sym, data) in records(coins):
            assert (key, sym) not in seen
            seen.add((key, sym))
            details[key][1] += float(data)
            coin[sym][key[1:]] += float(data)
        assert all(math.isclose(x[1], x[2], abs_tol=1.0e-6) for x in details.values())
        for key, (date, value) in records(days):
            assert key in details and date[:7] == key[0]
            idx = key[1:] + ((timestamp(date) - a) // 86400,)
            assert np.isnan(profit[idx])
            profit[idx] = float(value)
    assert np.isfinite(profit).all() and np.isfinite(summary).all()
    for m, (x, y) in enumerate(windows):
        np.testing.assert_allclose(
            profit[:, :, :, (x - a) // 86400 : (y - a) // 86400].sum(3),
            summary[:, :, :, m, 1],
            atol=1.0e-6,
            rtol=0,
        )
    np.testing.assert_allclose(np.stack(list(coin.values())).sum(0), profit.sum(3), atol=1.0e-6, rtol=0)
    np.testing.assert_allclose(summary[:, :, 0, :, 0], summary[:, :, 1, :, 0], atol=1.0e-6, rtol=0)
    np.testing.assert_allclose(summary[:, :, 0, :, 0], summary[:, :, 2, :, 0], atol=1.0e-6, rtol=0)
    print(n, n * 24, len(windows), dict(totals), flush=True)
    if totals["估算"]:
        raise ValueError("存在未取得报价的成交，保留覆盖率检查结果")
    return profit, summary, coin, proof, dict(totals)


def summarize(batch, files):
    raw, stats, coins, proof, counts = verify(files)
    days = raw.shape[-1]
    hours = 24 * days
    daily = raw.mean(0)
    r = np.random.default_rng(491092)
    matrices = []
    for size in (7, 28, 84):
        random = r.integers(days, size=(5000, (days + size - 1) // size))
        picks = ((random[:, :, None] + np.arange(size)) % days).reshape(len(random), -1)[:, :days]
        matrices.append(np.stack([np.bincount(v, minlength=days) for v in picks]).astype(float))
    figures = []
    changes = []
    for k, lag in enumerate(DELAYS):
        for j, arm in enumerate(MODELS):
            a = stats[:, j, k]
            result = a.sum(1).mean(0)
            ret = raw[:, j, k].sum(1) / hours
            figures.append(
                [
                    arm,
                    lag,
                    hours,
                    result[0] / hours,
                    ret.mean(),
                    ret.min(),
                    ret.max(),
                    int((ret > 0).sum()),
                    a[:, :, 2].max(),
                    result[3],
                    result[4] / hours,
                    result[5] / hours,
                    result[7],
                ]
            )
        for x, y in PAIRS:
            delta = daily[x, k] - daily[y, k]
            effects = stats[:, x, k] - stats[:, y, k]
            draws = [q for m in matrices for q in np.quantile((m @ delta) / hours, [0.025, 0.975])]
            gaps = effects[:, :, 1].sum(1) / hours
            average = float(gaps.mean())
            assert abs(average - delta.sum() / hours) < 1e-8
            contribution = {name: (c[:, x, k] - c[:, y, k]).mean() / hours for name, c in coins.items()}
            best = max(contribution, key=contribution.get)
            worst = min(contribution, key=contribution.get)
            fee = effects[:, :, 4].sum(1).mean() / hours
            funding = effects[:, :, 5].sum(1).mean() / hours
            price = average + fee + funding
            changes.append(
                [
                    MODELS[x],
                    MODELS[y],
                    lag,
                    average,
                    int((gaps > 0).sum()),
                    int((effects[:, :, 1].mean(0) > 0).sum()),
                    gaps.min(),
                    gaps.max(),
                    *draws,
                    best,
                    contribution[best],
                    average - contribution[best],
                    worst,
                    contribution[worst],
                    *[np.sort(delta)[:-i].sum() / hours for i in (1, 3, 7)],
                    price,
                    -fee,
                    -funding,
                ]
            )
    outputs = BASE / "review"
    outputs.mkdir(exist_ok=True)
    write_csv(
        outputs / (batch + ".csv"),
        [
            "方案",
            "成交延迟",
            "完整小时",
            "预估每小时",
            "复算每小时",
            "最低",
            "最高",
            "盈利起点",
            "最差月内回撤%",
            "订单数均值",
            "每小时交易成本",
            "每小时资金费支出",
            "平均调仓次数",
        ],
        figures,
    )
    write_csv(
        outputs / (batch + "-pairs.csv"),
        [
            "试验",
            "对照",
            "成交延迟",
            "每小时增量",
            "改善起点数",
            "改善月份数",
            "最低",
            "最高",
            "7日下界",
            "7日上界",
            "28日下界",
            "28日上界",
            "84日下界",
            "84日上界",
            "最大贡献币",
            "最大贡献",
            "去除后",
            "最小贡献币",
            "最小贡献",
            "去除最佳一日",
            "去除最佳三日",
            "去除最佳七日",
            "价格贡献",
            "费用贡献",
            "资金费贡献",
        ],
        changes,
    )
    frozen(
        outputs / (batch + "-verified.json"),
        dict(batches=files, hashes=proof, counts=counts, months=stats.shape[3], calendar=days),
    )
    print(batch, len(figures), len(changes))
    print("同向", changes[5])


if __name__ == "__main__":
    summarize(sys.argv[1], sys.argv[2:])
