from sim.group_ledger import frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from assemble import ROOT
import numpy as np
from collections import Counter, defaultdict
import csv, re, sys

OUT = ROOT / "iteration/blended/expanded"


def read_csv(n, suffix):
    with (ROOT / (n + suffix + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.reader(f))[1:]


def read_ledger(tag):
    totals = {}
    series = defaultdict(dict)
    contributions = defaultdict(dict)
    for r in read_csv(tag, ""):
        key = r[0], r[1], int(r[2]), int(r[3])
        assert key not in totals and int(r[5]) == 8592
        totals[key] = np.array([float(z) for z in r[6:18]])
    for r in read_csv(tag, "-days"):
        key = r[0], r[1], int(r[2]), int(r[3])
        assert r[4] not in series[key]
        series[key][r[4]] = float(r[5])
    for r in read_csv(tag, "-coins"):
        key = r[0], r[1], int(r[2]), int(r[3])
        assert r[4] not in contributions[key]
        contributions[key][r[4]] = float(r[5])
    assert set(totals) == set(series) == set(contributions)
    for k, t in totals.items():
        assert len(series[k]) == 358
        np.testing.assert_allclose(
            [sum(series[k].values()), sum(contributions[k].values()), t[1] * 8592],
            t[3],
            atol=1.0e-6,
            rtol=0.0,
        )
    return totals, series, contributions


def analyze(tag):
    assert re.fullmatch(r"yearblend[1-9][0-9]*", tag)
    references = [read_ledger(t) for t in ("yentry-year6", "yearless3")]
    statements, days, contracts = read_ledger(tag)
    result = []
    raw = []
    coverage = Counter()
    for r in read_csv(tag, "-source"):
        coverage[r[4]] += int(r[5])
    assert sum(coverage.values()) == sum(t[6] for t in statements.values())
    assert coverage["estimated"] == sum(t[7] for t in statements.values())
    rng = np.random.default_rng(181029)
    block = (rng.integers(358, size=(5000, 13, 1)) + np.arange(28)) % 358
    weights = np.stack([np.bincount(s, minlength=358) for s in block.reshape(5000, -1)[:, :358]])
    for name, cap, lag in sorted({(a, b, d) for a, b, c, d in statements}):
        omit = int(name.startswith("removed."))
        base = name.removeprefix("removed.")
        prior, period, coins = references[omit]
        keys = [(name, cap, i, lag) for i in range(6)]
        original = [(base, cap, i, lag) for i in range(6)]
        current = np.stack([statements[k] for k in keys])
        earlier = np.stack([prior[k] for k in original])
        assert not earlier[:, 7].any()
        effect = current - earlier
        diff = effect[:, 1]
        dates = sorted(period[original[0]])
        matrix = np.array([[days[k][t] - period[old][t] for t in dates] for k, old in zip(keys, original)])
        np.testing.assert_allclose(matrix.sum(1) / 8592, diff, rtol=0.0, atol=1.0e-8)
        average = matrix.mean(0)
        dayroll = np.quantile(weights @ average / 8592, [0.025, 0.975])
        ratios = Counter()
        for now, old in zip(keys, original):
            for sym in sorted(set(coins[old]) | set(contracts[now])):
                ratios[sym] += (contracts[now].get(sym, 0.0) - coins[old].get(sym, 0.0)) / 6.0
        assert abs(sum(ratios.values()) / 8592 - diff.mean()) < 1.0e-7
        extra_cost = effect[:, 4].mean() / 8592
        extra_carry = effect[:, 5].mean() / 8592
        top = max(ratios, key=ratios.get)
        row = [base, omit, cap, lag]
        raw.extend([*row, asset, v, v / 8592] for asset, v in sorted(ratios.items()))
        result.append(
            [
                *row,
                earlier[:, 1].mean(),
                current[:, 1].mean(),
                diff.mean(),
                diff.min(),
                diff.max(),
                int((diff > 1.0e-7).sum()),
                earlier[:, 2].max(),
                current[:, 2].max(),
                *dayroll,
                top,
                ratios[top] / 8592,
                diff.mean() - ratios[top] / 8592,
                np.sort(average)[:-3].sum() / 8592,
                diff.mean() + extra_cost + extra_carry,
                -extra_cost,
                -extra_carry,
                int(current[:, 6].sum()),
                int(current[:, 7].sum()),
                current[:, 8].sum(),
                current[:, 11].mean(),
            ]
        )
    write_csv(
        OUT / (tag + ".csv"),
        [
            "模型",
            "移除LAB",
            "仓位",
            "成交等待",
            "基线",
            "新每小时",
            "增益",
            "最低增益",
            "最高增益",
            "改善起点",
            "原回撤%",
            "新回撤%",
            "28日块下界",
            "28日块上界",
            "最大增益合约",
            "该合约每小时增益",
            "剔除首币贡献",
            "最佳三天归零",
            "价格贡献",
            "交易费用改善",
            "资金费改善",
            "成交笔数",
            "估价数",
            "未匹配名义额",
            "新平均持仓",
        ],
        result,
    )
    write_csv(
        OUT / (tag + "-effects.csv"),
        ["模型", "移除LAB", "仓位", "成交等待", "合约", "贡献", "每小时增量"],
        raw,
    )
    frozen(
        OUT / (tag + "-proof.json"),
        dict(
            counts=dict(coverage),
            estimates=coverage["estimated"],
            cases=len(statements),
            sources={
                p.name: digest(p)
                for t in (tag, "yentry-year6", "yearless3")
                for p in [ROOT / (t + s + ".csv") for s in ("", "-days", "-coins", "-source")]
            },
        ),
    )
    print(len(result), len(statements), dict(coverage))


if __name__ == "__main__":
    analyze(sys.argv[1])
