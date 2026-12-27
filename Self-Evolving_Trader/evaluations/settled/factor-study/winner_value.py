from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from family_report import CASES, ROOT, matches
from rebalance_report import bootstrap

KEY = "14acb82384deade005004971da29104d93ec55f4a99233212907fc6e73147d41"
SOURCE = ROOT.parents[1]
LOCATION = ROOT / "winner-follow"
PLAN = ROOT / "winner-follow.json"
BASE = ROOT / "net-positions-budget"
OPTIONS = read(PLAN)["design"]["variants"]
MARGINS = "价格影响 成本影响 资金费影响 预计平仓成本影响 净增量".split()
FIELDS = "年 递补 费用 启动 延迟".split()
TAGS = FIELDS + ["版本"]
PAIRS = [(3, 0), (3, 4), (3, 1), (1, 0), (2, 0), (1, 2), (4, 0), (5, 0), (6, 3), (6, 7), (6, 0), (7, 0)]
ORDER = ("干预后四小时", "下一个小时", "随后时段", "首次干预以前")
TIERS = ("regular", "pressure")


def check_inputs(year, omit, tier, sources):
    key = f"{tier}-{year}-{omit}"
    folder = LOCATION / key
    source = folder / "receipt.json"
    info = read(source)
    sources[key] = digest(source)
    assert info["design"] == digest(PLAN) == KEY
    assert info["source"] == digest(SOURCE / "winner_history.py")
    assert info["calculation"] == digest(SOURCE / "winner_orders.py")
    assert all(digest(folder / f) == sig for f, sig in info["files"].items())

    def rows(stem):
        return pd.read_csv(folder / (stem + ".csv"))

    n = 18 if tier == "regular" else 12
    a = rows("accounts")
    b = rows("baseline")
    rejected = rows("failed")
    cases = rows("cases")
    decisions = rows("profiles")
    fills = rows("movements")
    parts = rows("periods")
    assert len(a) == info["count"] and len(rejected) == info["failures"] and len(a) + len(rejected) == n * 8
    assert len(b) == n and b.收益误差.max() < 1.0e-6 and b.成本差.abs().max() < 1.0e-6
    assert (
        not a.duplicated(TAGS).any()
        and not parts.duplicated(TAGS + ["时段"]).any()
        and len(parts) == len(a) * 4
    )
    assert not cases.duplicated(FIELDS + ["时点", "期限"]).any()
    assert not decisions.duplicated(TAGS + ["时点"]).any() and not fills.duplicated(TAGS + ["时点"]).any()
    assert (decisions.首小时组合 > 0.0).all() and (decisions.首小时主合约 > decisions.首小时组合).all()
    assert (decisions.其他合约合计 < 0.0).all() and (decisions.入选金额 > 0).all()
    matches(decisions.首小时主合约 + decisions.其他合约合计, decisions.首小时组合)
    matches(decisions.入选金额 / 2, decisions.目标减持金额)
    assert np.array_equal((decisions.最近买卖差 < 0).astype(int), decisions.主动卖出占优)
    required = decisions[(decisions.版本 > 0) & ((decisions.版本 <= 5) | (decisions.主动卖出占优 > 0))]
    order = TAGS + ["时点"]
    match = required[order].merge(fills[order], on=order, how="outer", indicator=True)
    assert (match["_merge"] == "both").all()
    matches(np.where(fills.版本 >= 6, fills.版本 - 3, fills.版本), fills.动作)
    assert (fills.实减多头 >= 0).all() and (fills.实减空头 >= 0).all()
    assert (fills.计划金额 + 1.0e-6 >= fills.实减多头 + fills.实减空头).all()
    expected = decisions[decisions.版本 == 0]
    for horizon in [1, 4]:
        subset = cases[cases.期限 == horizon]
        assert len(subset) == len(expected)
    assert set(cases.期限.unique()) <= {1, 4, 5, 10}
    assert (cases[cases.可比 == 1].金额偏差百分比 <= 1.000001).all()
    matches(cases.双侧定向增量 - cases.双侧分散增量, cases.选币增量)
    matches(cases.双侧定向增量 - cases.单独减多增量 - cases.单独减空增量, cases.交互增量)
    matches(cases.双侧定向增量, cases[["价格影响", "成交成本影响", "资金费影响", "平仓准备影响"]].sum(1))
    matches(parts[MARGINS[:-1]].sum(1), parts.净增量)
    with np.load(folder / "hourly.npz", allow_pickle=False) as data:
        net = data["net"]
    assert net.shape[0] == len(a) and (a.小时 == net.shape[1]).all() and np.isfinite(net).all()
    matches(net.sum(1), a.净收益)
    matches(net.mean(1), a.每小时)
    matches(net.min(1), a.最差小时)
    matches(net.reshape(len(a), -1, 24).sum(2).min(1), a.最差日)
    nav = 10000 + np.column_stack([np.zeros(len(net)), net.cumsum(1)])
    matches(100.0 * (1.0 - nav / np.maximum.accumulate(nav, axis=1)).max(1), a.最大回撤)
    base = BASE / key
    assert all(digest(base / k) == h for k, h in read(base / "manifest.json")["files"].items())
    with np.load(base / "series.npz", allow_pickle=False) as data:
        old = data["net"]
    past = pd.read_csv(base / "table.csv")
    reference = past[past.版本 == 6].sort_values(["起点", "延迟"])
    current = a[a.版本 == 0].sort_values(["启动", "延迟"])
    assert np.array_equal(reference[["起点", "延迟"]].values, current[["启动", "延迟"]].values)
    matches(current.交易成本, reference.交易成本)
    matches(current.成交数, reference.成交数)
    matches(net[current.index], old[reference.index])
    return a, net, decisions, fills, cases, parts, rejected


def calculate(year, omit, tier, sources):
    raw, net, decisions, moves, cases, parts, missing = check_inputs(year, omit, tier, sources)
    if len(missing):
        return {}, [], [], [], [], missing.values.tolist()
    order = ["启动", "延迟"]
    grouped = {}
    annual = []
    impacts = []
    trades = []
    intervals = []
    control = raw[raw.版本 == 0].sort_values(order)
    count = len(control)
    for version, name in enumerate(OPTIONS):
        a = raw[raw.版本 == version].sort_values(order)
        assert len(a) == count and np.array_equal(a[order].values, control[order].values)
        grouped[version] = net[a.index].mean(0)
        curves = net[a.index] - net[control.index]
        orders = moves[moves.版本 == version]
        actual = orders[(orders.风控覆盖 == 0) & (orders.笔数 > 0)]
        candidates = decisions[decisions.版本 == version]
        assert len(orders) == a.发出减仓请求.sum() and len(actual) == a.调整次数.sum()
        assert a.触发时点.sum() == len(candidates)
        matches(a.实际减少多头.sum(), actual.实减多头.sum())
        matches(a.实际减少空头.sum(), actual.实减空头.sum())
        n = net.shape[1]
        tag = [year, omit, tier, version, name]
        subset = parts[parts.版本 == version]
        profile = subset.groupby(order, sort=True)[MARGINS + ["小时"]].sum()
        matches(profile.小时, a.小时)
        matches(profile.净增量, curves.sum(1))
        matches(profile.成本影响.to_numpy(), control.交易成本.to_numpy() - a.交易成本.to_numpy())
        matches(profile.资金费影响.to_numpy(), control.资金费.to_numpy() - a.资金费.to_numpy())
        matches(profile.预计平仓成本影响.to_numpy(), 0.0)
        annual.append(
            [
                *tag,
                n,
                count,
                a.每小时.mean(),
                a.每小时.min(),
                a.每小时.max(),
                a.最大回撤.max(),
                a.最差日.min(),
                a.最差小时.min(),
                a.交易成本.mean() / n,
                a.资金费.mean() / n,
                a.总换手.mean() / n,
                a.触发时点.mean(),
                a.调整次数.mean(),
                actual.时点.nunique(),
                a.未成交.sum(),
                a.部分成交.sum(),
                (curves.sum(1) > 1.0e-7).sum(),
                (curves.sum(1) < -1.0e-7).sum(),
            ]
        )
        if len(actual):
            profiles = actual.merge(candidates, on=TAGS + ["时点"], how="inner", validate="one_to_one")
            assert len(actual) == len(profiles)
            for coin, items in profiles.groupby("最高盈利合约"):
                trades.append(
                    [*tag, coin, len(items), items.时点.nunique(), items.实减多头.sum(), items.实减空头.sum()]
                )
        for mode, segment in subset.groupby("时段"):
            assert len(segment) == count
            impacts.append(
                [*tag, mode, ORDER[mode], segment.小时.mean(), *segment[MARGINS].mean().to_numpy()]
            )
    assert (parts.loc[parts.时段 == 3, "净增量"].abs() < 1.0e-6).all()
    for x, z in PAIRS:
        a = raw[raw.版本 == x].sort_values(order)
        b = raw[raw.版本 == z].sort_values(order)
        delta = net[a.index] - net[b.index]
        total = delta.sum(1)
        loss = (np.minimum(net[a.index], 0) - np.minimum(net[b.index], 0)).mean()
        miss = (np.maximum(net[b.index], 0) - np.maximum(net[a.index], 0)).mean()
        matches(loss - miss, delta.mean())
        intervals.append(
            [
                year,
                omit,
                tier,
                x,
                z,
                delta.shape[1],
                delta.mean(),
                (total > 1.0e-7).sum(),
                (total < -1.0e-7).sum(),
                count,
                a.最大回撤.max() - b.最大回撤.max(),
                a.最差日.min() - b.最差日.min(),
                loss,
                miss,
            ]
        )
    return grouped, annual, impacts, trades, intervals, []


def save(name, text, items):
    fields = text.split()

    def clean(x):
        if isinstance(x, (float, np.floating)):
            assert math.isfinite(x)
            return round(float(x), 9) or 0.0
        return x

    p = LOCATION / (name + ".csv")
    assert all(len(row) == len(fields) for row in items)
    write(p, fields, [[clean(value) for value in r] for r in items])
    return p.name, digest(p)


def main():
    sources = {}
    periods = {}
    annual = []
    tables = []
    trade_data = []
    pairwise = []
    failed = []
    cases = []
    for year, omit in (*CASES, (2022, 0)):
        for tier in TIERS:
            identity = year, omit, tier
            net, summary, impact, sales, duels, gaps = calculate(*identity, sources)
            periods[identity] = net
            annual.extend(summary)
            tables.extend(impact)
            trade_data.extend(sales)
            pairwise.extend(duels)
            failed.extend(gaps)
            if not omit and year > 2022:
                cases.append(pd.read_csv(LOCATION / f"{tier}-{year}-{omit}/cases.csv"))
    prefix = "年 递补 费用 版本 方案 "
    leaderboard = (
        prefix
        + "小时 路径 每小时 最差路径 最佳路径 回撤 最差日 最差小时 每小时成本 每小时资金费 每小时换手 触发均值 实际调整均值 实际调整整点数 未成交 部分成交 改善路径 恶化路径"
    )
    kinds = prefix + "时段编号 时段 小时 " + " ".join(MARGINS)
    comparisons = "年 递补 费用 版本 对照 小时 每小时增量 正增量路径 负增量路径 总路径 最差回撤变化 最差日变化 每小时减亏 每小时少赚"
    specs = {
        "yearly": (leaderboard, annual),
        "impact": (kinds, tables),
        "coins": (prefix + "合约 记录数 调仓整点数 多头减仓额 空头减仓额", trade_data),
        "duels": (comparisons, pairwise),
        "failed": ("年 递补 费用 启动 延迟 版本 原因", failed),
    }
    total = []
    benefit = []
    gates = []
    event_effect = []
    windows = []
    if not failed:
        all_data = pd.DataFrame(annual, columns=leaderboard.split())
        timing = pd.DataFrame(tables, columns=kinds.split())
        matches_table = pd.DataFrame(pairwise, columns=comparisons.split())
        signals = pd.concat(cases, ignore_index=True)
        assert not signals.duplicated(FIELDS + ["时点", "期限"]).any()
        for tier in TIERS:

            def focus(t):
                return t[(t.年 >= 2023) & (t.递补 == 0) & (t.费用 == tier)]

            tab = focus(all_data)
            logs = focus(timing)
            pairs = focus(matches_table)
            for arm, name in enumerate(OPTIONS):
                data = tab[tab.版本 == arm]
                assert len(data) == 4 and data.小时.sum() == 34896

                def mean(key):
                    return np.average(data[key], weights=data.小时)

                q = logs[logs.版本 == arm]
                delta = q.净增量.sum() / 34896
                matches(
                    mean("每小时") - delta,
                    np.average(tab[tab.版本 == 0].每小时, weights=tab[tab.版本 == 0].小时),
                )
                total.append(
                    [
                        tier,
                        arm,
                        name,
                        mean("每小时"),
                        delta,
                        data.回撤.max(),
                        data.最差日.min(),
                        data.最差小时.min(),
                        mean("每小时成本"),
                        mean("每小时资金费"),
                        mean("每小时换手"),
                        data.触发均值.sum(),
                        data.实际调整均值.sum(),
                        data.实际调整整点数.sum(),
                        data.改善路径.sum(),
                        data.恶化路径.sum(),
                    ]
                )
                for n, title in enumerate(ORDER):
                    record = q[q.时段编号 == n]
                    assert len(record) == 4
                    windows.append([tier, arm, name, n, title, *record[["小时", *MARGINS]].sum().to_numpy()])
            samples = []
            for year in range(2023, 2027):
                known = periods[year, 0, tier]
                values = np.vstack([known[0] * 0.0] + [known[x] - known[z] for x, z in PAIRS])
                samples.append(values.reshape(len(values), -1, 24).sum(2))
            stats = bootstrap(samples, 28)[1:]
            for (x, z), stat in zip(PAIRS, stats, strict=True):
                a = pairs[(pairs.版本 == x) & (pairs.对照 == z)]
                assert len(a) == 4

                def improvement(y, o):
                    s = periods[y, o, tier]
                    return (s[x] - s[z]).mean()

                direct = np.average(a.每小时增量, weights=a.小时)
                matches(direct, stat[0])
                positive = int((a.每小时增量 > 1.0e-8).sum())
                early = improvement(2022, 0)
                alt = improvement(2026, 1)
                risk = a.最差回撤变化.max()
                benefit.append(
                    [
                        tier,
                        x,
                        z,
                        direct,
                        positive,
                        risk,
                        alt,
                        early,
                        *stat[1:],
                        a.正增量路径.sum(),
                        a.负增量路径.sum(),
                        a.总路径.sum(),
                    ]
                )
                if x == 3 and z in (0, 4):
                    ok = direct > 1.0e-8 and (z == 4 or (positive >= 3 and risk <= 1.0 and alt > 1.0e-8))
                    gates.append([tier, x, z, int(ok)])
            events = signals[signals.费用 == tier]
            for group, subset in [
                ("全体", events),
                ("卖方占优", events[events.主动卖出占优 == 1]),
                ("买方或平衡", events[events.主动卖出占优 == 0]),
                ("新多头", events[events.是否新增多头 == 1]),
                ("原有多头", events[events.是否新增多头 == 0]),
            ]:
                for horizon in [1, 4, 5, 10]:
                    v = subset[subset.期限 == horizon]
                    for choice, part in (("全部", v), ("同额可比", v[v.可比 == 1])):
                        if part.empty:
                            continue
                        bucket = part.groupby("时点").mean(numeric_only=True)
                        stats = bucket.双侧定向增量
                        selection = bucket.选币增量
                        independent = 0
                        until = 0
                        for e in bucket.index:
                            if e < until:
                                continue
                            independent += 1
                            until = e + horizon * 3600
                        event_effect.append(
                            [
                                tier,
                                group,
                                horizon,
                                choice,
                                len(part),
                                len(bucket),
                                independent,
                                stats.mean(),
                                stats.median(),
                                selection.mean(),
                                (stats > 1.0e-7).sum(),
                                (selection > 1.0e-7).sum(),
                                bucket.单独减多增量.mean(),
                                bucket.单独减空增量.mean(),
                                bucket.交互增量.mean(),
                                bucket.成交成本影响.mean(),
                                bucket.平仓准备影响.mean(),
                                bucket.后续持仓差.mean(),
                            ]
                        )
    specs["total"] = (
        "费用 版本 方案 每小时 相对基准 回撤 最差日 最差小时 每小时成本 每小时资金费 每小时换手 触发均值 实际调整均值 实际调整整点数 改善路径 恶化路径",
        total,
    )
    specs["attribution"] = ("费用 版本 方案 时段编号 时段 小时 " + " ".join(MARGINS), windows)
    specs["difference"] = (
        "费用 版本 对照 每小时增量 改善年 最大年度回撤差 递补增量 早期压力年增量 分段下界 分段上界 多重比较下界 改善路径 恶化路径 路径数",
        benefit,
    )
    specs["follow-up"] = (
        "费用 情形 期限 范围 路径事件 触发整点 不重叠数 定向净增量 定向中位 选币增量 定向改善 选择改善 单独减多 单独减空 交互增量 成交成本影响 平仓准备影响 后续持仓差",
        event_effect,
    )
    specs["screen"] = ("费用 版本 对照 通过", gates)
    outputs = dict(save(k, *v) for k, v in specs.items())
    passed = bool(not failed and len(gates) == 4 and all(r[-1] for r in gates))
    frozen(
        LOCATION / "verified.json",
        dict(
            design=KEY,
            source=digest(Path(__file__)),
            receipts=sources,
            failed=len(failed),
            tables=outputs,
            consider=passed,
            profiles=len(annual),
            method="各策略按实际连续持仓核算全部小时。单次动作比较按同一已知持仓起算，同整点组合等权，定向与分散的差异另列等额且空头数量一致的样本。",
        ),
    )
    print(len(annual), len(failed), passed)
    print([r[:6] for r in total if r[1] in (0, 3, 4, 6)])
    print([r[:9] for r in benefit if r[1] == 3 and r[2] != 1])


if __name__ == "__main__":
    main()
