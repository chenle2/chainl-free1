import csv, math, sys
from collections import Counter, defaultdict
import numpy as np
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.group_ledger import frozen
from assemble import ROOT

DST = ROOT / "iteration/without-lab"


def load(tag, suffix):
    with (ROOT / (tag + suffix + ".csv")).open(encoding="utf-8-sig") as stream:
        return list(csv.reader(stream))[1:]


def inspect(tag):
    expected = {}
    coins = defaultdict(Counter)
    days = defaultdict(dict)
    for r in load(tag, ""):
        key = tuple(r[:4])
        assert key not in expected and int(r[5]) == 8592
        expected[key] = np.asarray([float(x) for x in r[6:]])
    for r in load(tag, "-coins"):
        key = tuple(r[:4])
        assert r[4] not in coins[key]
        coins[key][r[4]] = float(r[5])
    for r in load(tag, "-days"):
        key = tuple(r[:4])
        assert r[4] not in days[key]
        days[key][r[4]] = float(r[5])
    assert len(expected) == 144 and set(expected) == set(coins) == set(days)
    for k, x in expected.items():
        assert len(days[k]) == 358
        np.testing.assert_allclose(
            [math.fsum(coins[k].values()), math.fsum(days[k].values()), x[1] * 8592], x[3], atol=1e-6, rtol=0
        )
        if tag.startswith("yearless"):
            assert "LABUSDT" not in coins[k]
    return expected, coins, days


def audit(tag):
    a, old, before = inspect("yentry-year6")
    b, new, after = inspect(tag)
    assert set(a) == set(b)
    calendar = sorted(next(iter(before.values())))
    groups = sorted(set((key[0], key[1], key[3]) for key in a))
    output = []
    details = []
    for n, c, d in groups:
        keys = [(n, c, str(i), d) for i in range(6)]
        src = np.array([a[k] for k in keys])
        alt = np.array([b[k] for k in keys])
        prior = np.array([[before[k][m] for m in calendar] for k in keys])
        later = np.array([[after[k][m] for m in calendar] for k in keys])
        np.testing.assert_allclose(prior[:, :151], later[:, :151], atol=1.0e-6, rtol=0.0)
        annual = src[:, 1].mean()
        arithmetic = annual - np.mean([old[k]["LABUSDT"] for k in keys]) / 8592
        revised = alt[:, 1].mean()
        best = Counter()
        for k in keys:
            for sym in sorted(set(old[k]) | set(new[k])):
                if sym != "LABUSDT":
                    best[sym] += (new[k][sym] - old[k][sym]) / 6.0
        assert abs(sum(best.values()) / 8592 - revised + arithmetic) < 1.0e-6
        for sym, v in best.items():
            details.append([n, c, d, sym, v, v / 8592])
        weekly = np.sort(later.mean(0))
        combined = later.mean(0)
        out = [
            n,
            c,
            d,
            annual,
            arithmetic,
            src[:, 0].mean(),
            alt[:, 0].mean(),
            revised,
            revised - annual,
            revised - arithmetic,
            alt[:, 1].min(),
            alt[:, 1].max(),
            int((alt[:, 1] > 0).sum()),
            alt[:, 2].max(),
            int(alt[:, 6].sum()),
            int(alt[:, 7].sum()),
            float(alt[:, 8].sum()),
            weekly[:-7].sum() / 8592,
            (combined > 0).sum(),
            max(best, key=best.get),
            min(best, key=best.get),
        ]
        output.append(out)
    write_csv(
        DST / (tag + ".csv"),
        [
            "组合",
            "仓位",
            "延迟",
            "含LAB每小时",
            "扣除账面贡献",
            "原估价",
            "移除后估价",
            "移除后重算",
            "总变化",
            "换仓与资金路径贡献",
            "最低每小时",
            "最高每小时",
            "盈利起点",
            "最高回撤%",
            "模拟成交总笔数",
            "待匹配",
            "待匹配名义额",
            "最佳七天归零后",
            "正收益日",
            "受益最多",
            "受损最多",
        ],
        output,
    )
    write_csv(
        DST / (tag + "-contracts.csv"), ["组合", "仓位", "延迟", "合约", "净收益变化", "每小时变化"], details
    )
    frozen(
        DST / (tag + "-proof.json"),
        dict(
            missing=sum(r[15] for r in output),
            source={
                f.name: digest(f)
                for t in ("yentry-year6", tag)
                for f in [ROOT / (t + s + ".csv") for s in ("", "-coins", "-days")]
            },
        ),
    )
    print(tag, len(output), sum(r[14] for r in output), sum(r[15] for r in output))


if __name__ == "__main__":
    audit(sys.argv[1])
