from __future__ import annotations

import csv
from collections import defaultdict
import sys, re
import numpy as np
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.group_ledger import frozen
from assemble import ROOT


def samples(path):
    with path.open(encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        next(reader)
        return list(reader)


def main(tag):
    if not re.fullmatch(r"year[0-9]+", tag):
        raise ValueError(tag)
    label = "yentry-" + tag
    ledger, dates, symbols = [ROOT / f"{label}{suffix}.csv" for suffix in ("", "-days", "-coins")]
    overview = samples(ledger)
    assert len(overview) == 144 and not any(int(r[13]) for r in overview)
    earnings = defaultdict(dict)
    assets = defaultdict(dict)
    for row in samples(dates):
        key = tuple(row[:4])
        assert row[4] not in earnings[key]
        earnings[key][row[4]] = np.asarray(row[5:], float)
    for row in samples(symbols):
        key = tuple(row[:4])
        assert row[4] not in assets[key]
        assets[key][row[4]] = float(row[5])
    calendar = sorted(next(iter(earnings.values())))
    assert len(calendar) == 358
    coins = sorted({s for record in assets.values() for s in record})
    daily = {}
    measured = {}
    months = sorted({d[:7] for d in calendar})
    for record in overview:
        key = tuple(record[:4])
        s = np.stack([earnings[key][date] for date in calendar])
        assert len(earnings[key]) == len(s)
        c = np.array([assets[key].get(name, 0.0) for name in coins])
        np.testing.assert_allclose(
            [c.sum(), s[:, 0].sum(), s[:, 1].mean(), s[:, 3].sum()],
            [float(record[i]) for i in (9, 9, 17, 11)],
            rtol=0,
            atol=1e-6,
        )
        daily[key] = s
        measured[key] = c
    rng = np.random.default_rng(852063)
    blocks = []
    for n in (7, 28, 56):
        starts = rng.integers(0, 358, size=(5000, (358 + n - 1) // n))
        index = (starts[:, :, None] + np.arange(n)) % 358
        blocks.append(np.stack([np.bincount(i, minlength=358) for i in index.reshape(5000, -1)[:, :358]]))
    allresults = []
    changed = []
    for name, kind, lag in sorted(set((a, b, d) for a, b, c, d in daily)):
        scope = [(name, kind, str(i), lag) for i in range(6)]
        data = np.stack([daily[key] for key in scope])
        pnl, usage, cost, carry = data.mean(0).T
        cp = np.stack([measured[key] for key in scope]).mean(0)
        curve = np.r_[10000.0, 10000.0 + pnl.cumsum()]
        assert curve.min() > 0
        loss = 100 * (1.0 - curve / np.maximum.accumulate(curve)).max()
        peaking = int(cp.argmax())
        worst = int(cp.argmin())
        monthly = np.asarray([sum(pnl[i] for i, d in enumerate(calendar) if d.startswith(m)) for m in months])
        assert np.isclose(monthly.sum(), pnl.sum())
        limit = [np.sort(pnl)[:-i].sum() / 8592 for i in (1, 3, 7)]
        concentration = [np.sort(cp)[:-i].sum() / 8592 for i in (1, 3)]
        ci = [x for w in blocks for x in np.quantile(w @ pnl / 8592, [0.025, 0.975])]
        allresults.append(
            [
                name,
                kind,
                lag,
                pnl.sum() / 8592,
                usage.mean(),
                pnl.sum() / 8592 * 10000 / usage.mean(),
                loss,
                (pnl > 0).sum(),
                (monthly > 0).sum(),
                months[np.argmax(monthly)],
                monthly.max(),
                months[np.argmin(monthly)],
                monthly.min(),
                calendar[pnl.argmax()],
                pnl.max(),
                calendar[pnl.argmin()],
                pnl.min(),
                coins[peaking],
                cp[peaking],
                coins[worst],
                cp[worst],
                *limit,
                *concentration,
                *ci,
            ]
        )
        if not name.startswith("confirm-"):
            continue
        others = [(name[8:], kind, str(i), lag) for i in range(6)]
        diff = pnl - np.stack([daily[key] for key in others]).mean(0)[:, 0]
        each = cp - np.stack([measured[key] for key in others]).mean(0)
        mdelta = np.array([sum(diff[i] for i, d in enumerate(calendar) if d.startswith(m)) for m in months])
        assert np.isclose(diff.sum(), each.sum())
        changed.append(
            [
                name,
                kind,
                lag,
                diff.sum() / 8592,
                int(np.sum(mdelta > 1e-5)),
                int(np.sum(mdelta < -1e-5)),
                months[mdelta.argmax()],
                mdelta.max(),
                (diff.sum() - mdelta.max()) / 8592,
                coins[each.argmax()],
                each.max(),
                (diff.sum() - each.max()) / 8592,
                coins[each.argmin()],
                each.min(),
                np.sort(each)[:-3].sum() / 8592,
            ]
        )
    out = ROOT / "iteration/entry-quality"
    out.mkdir(exist_ok=True)
    write_csv(
        out / (tag + ".csv"),
        [
            "规则",
            "仓位",
            "延迟",
            "每小时",
            "平均持仓",
            "每万元持仓每小时收益",
            "六起点等权按日回撤%",
            "盈利日数",
            "盈利月数",
            "最佳月",
            "增益",
            "最差月",
            "月净收益",
            "最佳日",
            "当日收益",
            "最差日",
            "当日净收益",
            "最佳币",
            "合约收益",
            "最差币",
            "合约净收益",
            "去一日",
            "去三日",
            "去七日",
            "去一币",
            "去三币",
            "七日块下界",
            "七日块上界",
            "28日块下界",
            "28日块上界",
            "56日块下界",
            "56日块上界",
        ],
        allresults,
    )
    write_csv(
        out / (tag + "-effects.csv"),
        [
            "规则",
            "仓位",
            "延迟",
            "每小时增量",
            "改善月份",
            "恶化月份",
            "最高贡献月",
            "贡献",
            "去掉该月",
            "最高增益币",
            "增益",
            "去掉该币",
            "最低增益币",
            "影响",
            "去掉前三币",
        ],
        changed,
    )
    frozen(out / (tag + "-receipt.json"), {path.name: digest(path) for path in [ledger, dates, symbols]})
    print(len(allresults), len(changed), len(coins))


if __name__ == "__main__":
    main(sys.argv[1])
