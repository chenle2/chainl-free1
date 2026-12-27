from pathlib import Path
import pandas as pd
import numpy as np
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.live_table import write
from family_report import CASES, FOLDER, ROOT, INDEX, CONFIG, matches, aggregate
from sim.forward_report import LABELS

DIR = ROOT / "family-coverage"
INTENT = "c2b46b66d0a2c544a598d8a2342300d89c5cdc162ee3d910110c8a41dadfea4b"
BASE = "f74344b984a666097e788bba5673d95dc21c980fa9ad97d147d3a54e75c783ad"
SOURCE = ROOT.parents[1]
ORDER = "年 剔除LAB 情景 策略 复投 原配置 小时 路径 未完成 每小时 最差起点 最佳起点 盈利路径 盈利月 平均回撤 最差回撤 最差日 最差小时 成本每小时 资金费每小时 平均持仓 调仓每小时 部分成交 未成交 最大贡献 合约贡献 扣当年第一合约 扣年度最佳三天 最高敞口权益比 敞口超权益小时"
TOTAL = "区间 情景 策略 复投 原配置 小时 路径 每小时 盈利年 最弱年 最低路径 盈利路径 盈利月 平均回撤 最差回撤 最差日 最差小时 成本每小时 资金费每小时 平均持仓 调仓每小时 扣当年第一合约 扣年度最佳三天"


def validated(year, omit, role):
    basic = role in ("regular", "pressure")
    folder = (FOLDER if basic else DIR) / f"{role}-{year}-{omit}"
    file = folder / "verified.json"
    data = read(file)
    assert data["trial"] == CONFIG and data["method"] == (BASE if basic else INTENT)
    assert digest(SOURCE / ("family_benchmark.py" if basic else "family_coverage.py")) == data["source"]
    assert all(digest(folder / name) == v for name, v in data["files"].items())
    a = pd.read_csv(folder / "summary.csv")
    c = pd.read_csv(folder / "assets.csv")
    failed = pd.read_csv(folder / "shortfalls.csv")
    total = {"regular": 306, "pressure": 204, "direct": 300, "slow": 240}[role]
    assert len(a) + len(failed) == total and len(failed) == data["failed"] and len(a) == data["rows"]
    assert (a.年 == year).all() and (a.去除LAB == omit).all()
    with np.load(folder / "paths.npz", allow_pickle=False) as saved:
        net = saved["hourly"]
        if not basic:
            gross = saved["gross"]
            matches(gross.mean(1), a.平均持仓)
            matches((gross / (10000.0 + net.cumsum(1))).max(1), a.最高敞口权益比)
    assert net.shape == (len(a), {2023: 8760, 2024: 8784, 2025: 8760, 2026: 8592}[year])
    assert np.isfinite(net).all()
    matches(net.sum(1), a.净收益)
    matches(net.mean(1), a.每小时)
    matches(net.min(1), a.最差小时)
    matches(net.reshape(len(a), -1, 24).sum(2).min(1), a.最差日)
    values = 10000.0 + np.column_stack((np.zeros(len(a)), net.cumsum(1)))
    matches(values.min(1), a.最低权益)
    matches(100 * (1 - values / np.maximum.accumulate(values, axis=1)).max(1), a.最大回撤)
    keys = ["费用", *INDEX]
    assert not a.duplicated(keys).any()
    matches(c.groupby(keys).净收益.sum().reindex(a.set_index(keys).index), a.净收益)
    return a, c, net, failed, digest(file)


def program(year, omit):
    results = [validated(year, omit, role) for role in ("regular", "pressure", "direct", "slow")]
    a = pd.concat([r[0] for r in results], ignore_index=True)
    c = pd.concat([r[1] for r in results], ignore_index=True)
    z = np.vstack([r[2] for r in results])
    errors = [row for r in results for row in r[3].values.tolist()]
    assert not a.duplicated(["费用", *INDEX]).any()
    assert set(a.策略) == set(LABELS)
    assert not omit or "LABUSDT" not in set(c.合约)
    return a, c, z, errors, [r[4] for r in results]


def table(year, omit):
    a, c, net, errors, proof = program(year, omit)
    daily = net.reshape(len(a), -1, 24).sum(2)
    dates = pd.date_range(f"{year}-01-01", periods=daily.shape[1])
    full = []
    common = []
    monthly = []
    worst = []
    for (tier, name, cap), d in a.groupby(["费用", "策略", "复投"], sort=True):
        key = [year, omit, tier, name, int(cap)]
        portfolio = c[(c.费用 == tier) & (c.策略 == name) & (c.复投 == cap)]
        phase = {"positions-12h": 12, "positions-24h": 24, "rate": 48}.get(name, 6)
        lags = 3 if tier == "regular" else 2
        assert (d.启动 < phase).all()
        for family in (0, 1):
            g = d if family else d[d.启动 < 6]
            coins = portfolio if family else portfolio[portfolio.启动 < 6]
            if not len(g):
                continue
            coin = coins.groupby("合约", sort=True).净收益.sum() / len(g)
            x = daily[g.index].mean(0)
            series = pd.Series(x, index=dates)
            months = series.groupby(series.index.month).sum()
            matches(x.sum(), coin.sum())
            hours = len(x) * 24
            count = (phase if family else 6) * lags
            assert len(g) <= count and g.原配置.nunique() == 1
            leading = coin.idxmax()
            extra = x.copy()
            extra[np.argsort(x)[-3:]] = 0.0
            high = coin[leading]
            values = [
                *key,
                int(g.原配置.iloc[0]),
                hours,
                len(g),
                count - len(g),
                g.每小时.mean(),
                g.每小时.min(),
                g.每小时.max(),
                int((g.净收益 > 0).sum()),
                int((months > 0).sum()),
                g.最大回撤.mean(),
                g.最大回撤.max(),
                g.最差日.min(),
                g.最差小时.min(),
                g.综合交易成本.mean() / hours,
                g.资金费.mean() / hours,
                g.平均持仓.mean(),
                g.调仓额.mean() / hours,
                g.部分.sum(),
                g.缺失.sum(),
                leading,
                high,
                (x.sum() - high) / hours,
                extra.sum() / hours,
                g.最高敞口权益比.max(),
                int(g.敞口超权益小时.sum()),
            ]
            if family:
                full.append(values)
            else:
                common.append(values)
                monthly.extend([*key, int(m), int(sum(dates.month == m) * 24), v] for m, v in months.items())
                low = g.最差日.idxmin()
                when = np.argmin(daily[low])
                worst.append(
                    [
                        *key,
                        int(a.loc[low, "启动"]),
                        int(a.loc[low, "延迟秒"]),
                        str(dates[when].date()),
                        daily[low, when],
                        a.loc[low, "最低权益"],
                        a.loc[low, "最高敞口权益比"],
                    ]
                )
    return common, full, monthly, worst, proof, errors


def save(file, header, table):
    assert all(len(r) == len(header.split()) for r in table)
    path = DIR / (file + ".csv")

    def clean(v):
        if isinstance(v, (float, np.floating)):
            assert np.isfinite(v)
            return round(float(v), 8) or 0.0
        return v

    write(path, header.split(), [[clean(v) for v in row] for row in table])
    return path.name, digest(path)


def run():
    assert digest(ROOT / "family-coverage.json") == INTENT
    previous = read(FOLDER / "conclusion.json")
    assert all(digest(FOLDER / f) == v for f, v in previous["files"].items())
    common, full, months, worst, receipts, problems = [], [], [], [], {}, []
    for y, o in CASES:
        a, b, c, d, p, e = table(y, o)
        common.extend(a)
        full.extend(b)
        months.extend(c)
        worst.extend(d)
        receipts[f"{y}-{o}"] = p
        problems.extend(e)
    indexed = ["年", "剔除LAB", "情景", "策略", "复投"]
    former = pd.read_csv(FOLDER / "annual.csv").set_index(indexed)
    base = pd.DataFrame(common, columns=ORDER.split())
    basis = pd.DataFrame(full, columns=ORDER.split())
    sample = base.set_index(indexed).loc[former.index]
    matches(sample.iloc[:, :-4].select_dtypes("number"), former.iloc[:, :-4].select_dtypes("number"))
    assert (sample.最大贡献 == former.最大贡献).all()
    old = pd.read_csv(ROOT / "ranking-pace/evaluation.csv")
    for _, row in old[old.延迟 == -1].iterrows():
        match = basis[
            (basis.年 == row.年)
            & (basis.剔除LAB == row.排除LAB)
            & (basis.策略 == row.标识)
            & (basis.情景 == "regular")
        ]
        assert len(match) == 1
        matches(match.每小时.iloc[0], row.每小时)
        matches(match.平均回撤.iloc[0], row.平均回撤)
    totals = aggregate(base)
    extra = aggregate(basis)
    files = dict(
        [
            save("common", ORDER, common),
            save("full", ORDER, full),
            save("comparison", TOTAL, totals),
            save("cycle", TOTAL, extra),
            save("months", "年 剔除LAB 情景 策略 复投 月 小时 净收益", months),
            save(
                "worst",
                "年 剔除LAB 情景 策略 复投 起点 延迟秒 最差日 最差日收益 最低权益 最高敞口权益比",
                worst,
            ),
            save("failures", "年 去除LAB 费用 启动 策略 复投 延迟秒 原因 已成交笔数 部分 缺失", problems),
        ]
    )
    frozen(
        DIR / "summary.json",
        dict(
            plan=INTENT,
            trial=CONFIG,
            code=digest(Path(__file__)),
            inputs=receipts,
            files=files,
            failed=len(problems),
        ),
    )
    print(len(common), len(full), len(totals), len(months), len(problems))
    print(
        [
            (r[2], round(r[7], 4), r[8], round(r[13], 2))
            for r in sorted(totals, key=lambda t: -t[7])
            if r[0] == "四年" and r[1] == "regular" and r[4] == 1
        ]
    )


if __name__ == "__main__":
    run()
