from pathlib import Path
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write

ROOT = Path("evaluations/settled/factor-study/iteration/minute-fills")
FOLDER = ROOT / "family-benchmark"
CASES = ((2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1))
RULE = "f74344b984a666097e788bba5673d95dc21c980fa9ad97d147d3a54e75c783ad"
CONFIG = "b8d95f5b04a9f71c2650347c4c0581b2a64654a15aba7e7a069280d0cf60a026"
PROG = ROOT.parents[1] / "family_benchmark.py"
INDEX = ["策略", "复投", "启动", "延迟秒"]


def matches(x, y):
    np.testing.assert_allclose(x, y, atol=1.0e-6, rtol=0)


def read_all(year, omit, tier):
    p = FOLDER / f"{tier}-{year}-{omit}"
    proof = read(p / "verified.json")
    assert proof["trial"] == CONFIG and proof["method"] == RULE and proof["source"] == digest(PROG)
    assert all(digest(p / name) == v for name, v in proof["files"].items())
    a = pd.read_csv(p / "summary.csv")
    c = pd.read_csv(p / "assets.csv")
    fail = pd.read_csv(p / "shortfalls.csv")
    assert len(fail) == proof["failed"] and len(a) == proof["rows"]
    n = 18 if tier == "regular" else 12
    assert not a.duplicated(INDEX).any() and len(a) + len(fail) == n * 17
    with np.load(p / "paths.npz", allow_pickle=False) as f:
        net = f["hourly"]
    assert np.isfinite(net).all()
    matches(net.sum(1), a.净收益)
    matches(net.mean(1), a.每小时)
    matches(net.min(1), a.最差小时)
    nav = 10000.0 + np.column_stack((np.zeros(len(net)), net.cumsum(1)))
    matches(nav.min(1), a.最低权益)
    matches(100 * (1.0 - nav / np.maximum.accumulate(nav, axis=1)).max(1), a.最大回撤)
    matches(c.groupby(INDEX).净收益.sum().reindex(a.set_index(INDEX).index), a.净收益)
    daily = net.reshape(len(net), -1, 24).sum(2)
    matches(daily.min(1), a.最差日)
    receipts = {p.name: digest(p / "verified.json")}
    if tier == "regular":
        prior = ROOT / "ranking-pace" / (str(year) + ("-no-lab" if omit else ""))
        saved = read(prior / "proof.json")
        assert saved["failures"] == 0 and all(digest(prior / name) == v for name, v in saved["files"].items())
        x = pd.read_csv(prior / "annual.csv")
        y = pd.read_csv(prior / "coins.csv")
        with np.load(prior / "pnl.npz", allow_pickle=False) as f:
            days = f["values"]
        matches(days.sum(1), x.净收益)
        matches(days.min(1), x.最差日)
        fields = {
            "模型": "策略",
            "起点": "启动",
            "延迟": "延迟秒",
            "每小时净收益": "每小时",
            "交易成本": "综合交易成本",
            "资金费净支出": "资金费",
            "成交数": "成交笔数",
            "部分成交": "部分",
            "未成交": "缺失",
        }
        xx = x[x.起点 < 6].rename(columns=fields).assign(复投=0, 原配置=1, 去除LAB=omit, 费用=tier)
        yy = y[y.起点 < 6].rename(columns=fields).assign(复投=0, 去除LAB=omit, 费用=tier)
        assert len(xx) == 108
        a = pd.concat([a, xx], ignore_index=True)
        c = pd.concat([c, yy], ignore_index=True)
        daily = np.concatenate([daily, days[x.起点 < 6]], axis=0)
        receipts["positions-" + prior.name] = digest(prior / "proof.json")
    assert not a.duplicated(INDEX).any()
    matches(c.groupby(INDEX).净收益.sum().reindex(a.set_index(INDEX).index), a.净收益)
    matches(daily.sum(1), a.净收益)
    matches(a.小时, daily.shape[1] * 24)
    dates = pd.date_range(f"{year}-01-01", periods=daily.shape[1])
    records = []
    months = []
    contrib = []
    for (label, cap), d in a.groupby(["策略", "复投"], sort=True):
        key = [year, omit, tier, label, int(cap)]
        selected = c[(c.策略 == label) & (c.复投 == cap)]
        detail = selected.groupby("合约", sort=True).净收益.sum() / len(d)
        sub = daily[d.index].mean(0)
        ts = pd.Series(sub, index=dates)
        parts = ts.groupby(ts.index.month).sum()
        matches(sub.sum(), detail.sum())
        h = int(d.小时.iloc[0])
        assert len(d) <= n and int(d.原配置.nunique()) == 1
        extreme = detail.idxmax()
        exceptional = sub.copy()
        exceptional[np.argsort(sub)[-3:]] = 0.0
        q = detail[extreme]
        records.append(
            [
                *key,
                int(d.原配置.iloc[0]),
                h,
                len(d),
                n - len(d),
                d.每小时.mean(),
                d.每小时.min(),
                d.每小时.max(),
                int((d.净收益 > 0).sum()),
                int((parts > 0).sum()),
                d.最大回撤.mean(),
                d.最大回撤.max(),
                d.最差日.min(),
                d.最差小时.min(),
                d.综合交易成本.mean() / h,
                d.资金费.mean() / h,
                d.平均持仓.mean(),
                d.调仓额.mean() / h,
                d.部分.sum(),
                d.缺失.sum(),
                extreme,
                q,
                (sub.sum() - q) / h,
                exceptional.sum() / h,
                d.最高敞口权益比.max(),
                d.敞口超权益小时.sum(min_count=1),
            ]
        )
        months.extend([*key, int(m), int(sum(dates.month == m) * 24), amount] for m, amount in parts.items())
        contrib.extend([*key, s, value] for s, value in detail.items())
    paired = []
    a = a.copy()
    a.loc[a.策略 == "growth-short", "策略"] = "ridge-short"
    cash = a[a.复投 == 0].set_index(["策略", "启动", "延迟秒"])
    full = a[a.复投 == 1].set_index(["策略", "启动", "延迟秒"])
    for label in sorted(full.index.get_level_values(0).unique()):
        if label not in cash.index:
            continue
        fixed = cash.loc[label].sort_index()
        growth = full.loc[label].sort_index()
        both = fixed.index.intersection(growth.index)
        k = fixed.loc[both]
        z = growth.loc[both]
        if not len(z):
            continue
        paired.append(
            [
                year,
                omit,
                tier,
                label,
                len(z),
                k.每小时.mean(),
                z.每小时.mean(),
                (z.每小时 - k.每小时).mean(),
                int((z.每小时 > k.每小时).sum()),
                (z.最大回撤 - k.最大回撤).mean(),
                (z.最差日 - k.最差日).min(),
                (z.平均持仓 - k.平均持仓).mean(),
            ]
        )
    return receipts, records, months, contrib, paired, fail.values.tolist()


def emit(file, cols, rows):
    target = FOLDER / (file + ".csv")
    assert all(len(row) == len(cols.split()) for row in rows)

    def show(v):
        if pd.isna(v):
            return ""
        if isinstance(v, (float, np.floating)):
            return round(float(v), 8) or 0.0
        return v

    write(target, cols.split(), [[show(x) for x in row] for row in rows])
    return target.name, digest(target)


def aggregate(all_years):
    result = []
    for scope in ("四年", "剔除LAB并递补", "前三年"):
        choose = np.where(
            all_years.年 == 2026, all_years.剔除LAB == (1 if scope == "剔除LAB并递补" else 0), True
        )
        if scope == "前三年":
            choose = all_years.年 < 2026
        for (tier, model, cap), d in all_years.loc[choose].groupby(["情景", "策略", "复投"], sort=True):
            expected = 3 if scope == "前三年" else 4
            assert d.年.nunique() == len(d) <= expected
            if len(d) < expected or d.未完成.sum() > 0:
                continue
            weight = d.小时 / d.小时.sum()

            def rate(col):
                return (weight * d[col]).sum()

            result.append(
                [
                    scope,
                    tier,
                    model,
                    int(cap),
                    int(d.原配置.min()),
                    int(d.小时.sum()),
                    int(d.路径.sum()),
                    rate("每小时"),
                    int((d.每小时 > 0).sum()),
                    d.每小时.min(),
                    d.最差起点.min(),
                    int(d.盈利路径.sum()),
                    int(d.盈利月.sum()),
                    d.平均回撤.mean(),
                    d.最差回撤.max(),
                    d.最差日.min(),
                    d.最差小时.min(),
                    rate("成本每小时"),
                    rate("资金费每小时"),
                    rate("平均持仓"),
                    rate("调仓每小时"),
                    rate("扣当年第一合约"),
                    rate("扣年度最佳三天"),
                ]
            )
    return result


def run():
    assert digest(ROOT / "family-benchmark.json") == RULE
    sources, years, calendar, assets, pairs, errors = {}, [], [], [], [], []
    for y, o in CASES:
        for stress in ("regular", "pressure"):
            provenance, records, months, contributions, comp, missed = read_all(y, o, stress)
            sources.update(provenance)
            years.extend(records)
            calendar.extend(months)
            assets.extend(contributions)
            pairs.extend(comp)
            errors.extend(missed)
    key = "年 剔除LAB 情景 策略 复投 "
    order = (
        key
        + "原配置 小时 路径 未完成 每小时 最差起点 最佳起点 盈利路径 盈利月 平均回撤 最差回撤 最差日 最差小时 成本每小时 资金费每小时 平均持仓 调仓每小时 部分成交 未成交 最大贡献 合约贡献 扣当年第一合约 扣年度最佳三天 最高敞口权益比 敞口超权益小时"
    )
    merged = aggregate(pd.DataFrame(years, columns=order.split()))
    files = dict(
        [
            emit("annual", order, years),
            emit("months", key + "月 小时 净收益", calendar),
            emit("assets", key + "币种 净收益", assets),
            emit("failures", "年 剔除LAB 情景 启动 策略 复投 延迟 原因 成交笔数 部分 缺失", errors),
            emit(
                "paired",
                "年 剔除LAB 情景 策略 路径 固定每小时 复投每小时 变化 改善路径 回撤变化 最差日差异最小值 持仓变化",
                pairs,
            ),
            emit(
                "comparison",
                "区间 情景 策略 复投 原配置 小时 路径 每小时 盈利年 最弱年 最低路径 盈利路径 盈利月 平均回撤 最差回撤 最差日 最差小时 成本每小时 资金费每小时 平均持仓 调仓每小时 扣当年第一合约 扣年度最佳三天",
                merged,
            ),
        ]
    )
    frozen(
        FOLDER / "conclusion.json",
        dict(rule=RULE, code=digest(Path(__file__)), sources=sources, files=files, failed=len(errors)),
    )
    print(len(years), len(merged), len(pairs), len(errors))
    print(
        [
            (r[2], round(r[7], 4), r[8], round(r[13], 3))
            for r in sorted(merged, key=lambda r: -r[7])
            if r[0] == "四年" and r[1] == "regular" and r[3] == 0
        ][:12]
    )


if __name__ == "__main__":
    run()
