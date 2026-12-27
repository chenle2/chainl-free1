from pathlib import Path
import sys
import math
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.live_table import write
from sim.regime_observation import digest
from rebalance_report import bootstrap
from family_review import validated, ROOT, SOURCE, CASES, matches

HOME = ROOT / "hold-adjustment"
PLAN = "a081625c584b22e54491fab15ea3c7ce29bde4c9c9d54d67f5b556c0b1badca6"
KEY = ["起点", "延迟", "版本"]


def read_data(year, omit, tier, versions):
    original, _, control, missed, proof = validated(year, omit, "slow")
    assert not len(missed)
    logs = {}
    missing = []
    tables = []
    events = []
    gains = []
    outcomes = []
    lags = 3 if tier == "regular" else 2
    for half in (0, 1):
        folder = HOME / f"{tier}-{year}-{omit}-{half}"
        record = read(folder / "checked.json")
        logs[folder.name] = digest(folder / "checked.json")
        assert record["plan"] == PLAN and record["baseline"] == proof
        assert record["program"] == digest(SOURCE / "hold_path.py") and record["engine"] == digest(
            SOURCE / "hold_quantity.py"
        )
        assert all(digest(folder / name) == v for name, v in record["files"].items())
        sample = pd.read_csv(folder / "results.csv")
        symbols = pd.read_csv(folder / "coins.csv")
        changes = pd.read_csv(folder / "changes.csv")
        failed = pd.read_csv(folder / "unavailable.csv")
        with np.load(folder / "pnl.npz", allow_pickle=False) as f:
            net = f["net"]
        assert (sample.起点 % 2 == half).all()
        assert len(sample) + len(failed) == 24 * lags * len(versions)
        assert len(sample) == record["rows"] and len(failed) == record["missing"]
        assert np.isfinite(net).all() and len(net) == len(sample)
        assert set(sample.版本) <= set(versions)
        assert not sample.duplicated(KEY).any() and (sample.情景 == tier).all()
        matches(net.sum(1), sample.净收益)
        matches(net.mean(1), sample.每小时)
        matches(net.min(1), sample.最差小时)
        matches(net.reshape(len(sample), -1, 24).sum(2).min(1), sample.最差日)
        matches(symbols.groupby(KEY).净收益.sum().reindex(sample.set_index(KEY).index), sample.净收益)
        nav = 10000 + np.column_stack((np.zeros(len(net)), net.cumsum(1)))
        assert nav.min() > 0
        matches(100 * (1.0 - nav / np.maximum.accumulate(nav, axis=1)).max(1), sample.最大回撤)
        for field, rule in [("减仓次数", "减仓"), ("恢复次数", "恢复")]:
            act = changes[(changes.动作 == rule) & (abs(changes.仓位改动) > 1.0e-7)]
            totals = act.groupby(KEY).size().reindex(sample.set_index(KEY).index, fill_value=0)
            matches(totals, sample[field])
        assert (changes.loc[changes.动作 == "减仓", "仓位改动"] <= 1.0e-7).all()
        assert (changes.loc[changes.动作 == "恢复", "仓位改动"] >= -1.0e-7).all()
        if len(changes):
            assert (changes.loc[changes.版本.isin([1, 4, 5, 6]), "已有多头"] == 1).all()
            assert (changes.loc[changes.版本 == 3, "已有多头"] == 0).all()
            assert changes[changes.动作 == "恢复"].版本.isin([5, 6]).all()
        missing.extend(failed.values.tolist())
        gains.append(net)
        events.append(changes)
        tables.append(sample)
        outcomes.append(symbols)
    data = pd.concat(tables, ignore_index=True)
    prices = np.concatenate(gains)
    active = original[original.费用 == tier].sort_values(["启动", "延迟秒"])
    base = data[data.版本 == 0].sort_values(["起点", "延迟"])
    assert len(base) == 48 * lags
    matches(active[["启动", "延迟秒"]].values, base[["起点", "延迟"]].values)
    matches(control[active.index], prices[base.index])
    return (
        data,
        base,
        prices,
        pd.concat(events, ignore_index=True),
        pd.concat(outcomes, ignore_index=True),
        missing,
        logs,
    )


def statistics(y, o, tier, versions):
    a, b, paths, changes, membership, errors, logs = read_data(y, o, tier, versions)
    original = paths[b.index]
    duration = paths.shape[1]
    dates = pd.date_range(f"{y}-01-01", periods=duration // 24)
    primary = membership[membership.版本 == 0].groupby("合约").净收益.sum() / len(b)
    observations = []
    coins = []
    by_date = []
    series = {}
    for v in versions:
        rows = a[a.版本 == v].sort_values(["起点", "延迟"])
        if len(rows) != len(b):
            assert len(rows) < len(b)
            continue
        matches(b[["起点", "延迟"]], rows[["起点", "延迟"]])
        pair = paths[rows.index] - original
        matches(pair.mean(1), rows.增量)
        d = pair.mean(0).reshape(-1, 24).sum(1)
        series[v] = d
        alpha = membership[membership.版本 == v].groupby("合约").净收益.sum() / len(rows)
        diff = alpha.subtract(primary, fill_value=0.0)
        matches(diff.sum(), d.sum())
        concentrated = diff.idxmax()
        name = rows.规则.iloc[0]
        key = [y, o, tier, v, name]
        coins.extend([*key, s, x] for s, x in diff.items())
        monthly = pd.Series(d).groupby(dates.month).sum()
        by_date.extend([*key, int(m), z] for m, z in monthly.items())
        fee = (rows.交易成本.mean() - b.交易成本.mean()) / duration
        funded = (rows.资金费.mean() - b.资金费.mean()) / duration
        added = pair.mean() + fee + funded
        when = pair[original < 0].sum() / pair.size
        earlier = pair[original >= 0].sum() / pair.size
        matches(pair.mean(), when + earlier)
        draw = rows.最大回撤.mean() - b.最大回撤.mean()
        touched = changes[(changes.版本 == v) & (changes.动作 == "减仓") & (abs(changes.仓位改动) > 1.0e-7)]
        patterns = len(touched[["时间", "合约"]].drop_duplicates())
        count_days = touched.时间.str[:10].nunique() if patterns else 0
        grp = (pair.mean(1)).reshape(48, -1).mean(1)
        observations.append(
            [
                *key,
                len(rows),
                duration,
                rows.每小时.mean(),
                pair.mean(),
                int((grp > 1.0e-8).sum()),
                int((grp < -1.0e-8).sum()),
                rows.最大回撤.mean(),
                draw,
                rows.最大回撤.max(),
                rows.最差日.min(),
                rows.最差小时.min(),
                (rows.平均持仓.mean() - b.平均持仓.mean()),
                (rows.调仓额.mean() - b.调仓额.mean()) / duration,
                fee,
                funded,
                added,
                when,
                earlier,
                patterns,
                count_days,
                rows.减仓次数.sum(),
                rows.恢复次数.sum(),
                concentrated,
                diff[concentrated] / duration,
                (diff.sum() - diff[concentrated]) / duration,
                int((monthly > 1.0e-8).sum()),
            ]
        )
    return observations, by_date, coins, series, errors, logs


def emit(tier, name, cols, rows):
    def tidy(v):
        if isinstance(v, (np.floating, float)):
            assert math.isfinite(v)
            return round(float(v), 9) or 0.0
        return v

    p = HOME / (tier + "-" + name + ".csv")
    assert all(len(r) == len(cols.split()) for r in rows)
    write(p, cols.split(), [[tidy(v) for v in r] for r in rows])
    return p.name, digest(p)


def main(tier):
    method = ROOT / "hold-adjustment.json"
    assert digest(method) == PLAN and all(digest(ROOT / k) == v for k, v in read(method)["sources"].items())
    assert tier in ("regular", "pressure")
    previous = None
    if tier == "regular":
        versions = list(range(7))
    else:
        policy = HOME / "regular-conclusion.json"
        saved = read(policy)
        assert all(digest(HOME / f) == v for f, v in saved["files"].items())
        previous = digest(policy)
        versions = [0] + saved["passed"]
        assert len(versions) > 1
    years = []
    monthly = []
    symbols = []
    failures = []
    record = {}
    data = {}
    for y, o in CASES:
        obs, month, coins, series, errors, sign = statistics(y, o, tier, versions)
        record.update(sign)
        years.extend(obs)
        monthly.extend(month)
        symbols.extend(coins)
        failures.extend(errors)
        for v, returns in series.items():
            data[y, o, v] = returns
    prefix = "年 剔除LAB 情景 版本 规则 "
    cols = (
        prefix
        + "路径 小时 每小时 增量 改善起点 恶化起点 平均回撤 回撤变化 最差回撤 最差日 最差小时 平均持仓变化 调仓变化 交易成本变化 资金费变化 价格变化 原亏损变化 原盈利变化 减仓时点 决策日 减仓成交数 恢复成交数 最大增量合约 首项贡献 去首项增量 改善月"
    )
    table = pd.DataFrame(years, columns=cols.split())
    summary = []
    complete = [v for v in versions if len(table[table.版本 == v]) == 5]
    failed_versions = list(set(versions) - set(complete))
    for o in (0, 1):
        blocks = [
            np.stack([data[y, (o if y == 2026 else 0), v] for v in complete])
            for y in (2023, 2024, 2025, 2026)
        ]
        bands = bootstrap(blocks, 7) if len(complete) > 1 else [(0.0, 0.0, 0.0, 0.0)]
        for v, (average, lo, hi, corrected) in zip(complete, bands, strict=True):
            g = table[(table.版本 == v) & ((table.年 < 2026) | (table.剔除LAB == o))]

            def rate(k):
                return (g[k] * g.小时).sum() / g.小时.sum()

            matches(rate("增量"), average)
            summary.append(
                [
                    tier,
                    v,
                    g.规则.iloc[0],
                    o,
                    rate("每小时"),
                    average,
                    int((g.增量 > 1.0e-8).sum()),
                    g.平均回撤.mean(),
                    g.回撤变化.max(),
                    g.最差回撤.max(),
                    g.最差日.min(),
                    rate("价格变化"),
                    rate("交易成本变化"),
                    rate("资金费变化"),
                    rate("去首项增量"),
                    g.改善月.sum(),
                    g.改善起点.sum(),
                    g.恶化起点.sum(),
                    g.减仓时点.sum(),
                    g.决策日.sum(),
                    lo,
                    hi,
                    corrected,
                ]
            )
    flags = []
    for r in summary:
        if r[3] or not r[1]:
            continue
        sel = table[table.版本 == r[1]]
        alternate = sel[sel.剔除LAB == 1].增量.min()
        dd = sel.回撤变化.max()
        qualifies = r[5] > 0 and r[6] >= 3 and alternate > 0 and dd <= 1.0
        flags.append([tier, r[1], r[2], r[5], r[6], alternate, dd, int(qualifies)])
    accepted = [r[1] for r in flags if r[-1]]
    files = dict(
        [
            emit(tier, "annual", cols, years),
            emit(tier, "months", prefix + "月 净收益增量", monthly),
            emit(tier, "contracts", prefix + "合约 净收益增量", symbols),
            emit(tier, "failures", "年 剔除LAB 情景 起点 延迟 版本 规则 原因", failures),
            emit(
                tier,
                "summary",
                "情景 版本 规则 剔除LAB 每小时 增量 改善年 平均回撤 最大增幅 最差回撤 最差日 价格变化 交易成本变化 资金费变化 去首项增量 改善月 改善起点 恶化起点 减仓时点 决策日 七日下限 七日上限 同时比较下限",
                summary,
            ),
            emit(tier, "selection", "情景 版本 规则 增量 改善年 递补增量 回撤变化 数值通过", flags),
        ]
    )
    frozen(
        HOME / (tier + "-conclusion.json"),
        dict(
            plan=PLAN,
            previous=previous,
            files=files,
            failed=len(failures),
            incomplete=failed_versions,
            passed=accepted,
            inputs=record,
            code=digest(Path(__file__)),
        ),
    )
    print(tier, len(years), len(failures), accepted)
    print([(r[1], round(r[5], 6), r[6], round(r[8], 5)) for r in summary if not r[3]])


if __name__ == "__main__":
    main(sys.argv[1])
