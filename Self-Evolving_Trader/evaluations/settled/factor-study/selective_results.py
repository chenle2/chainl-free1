from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import pandas as pd
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.live_table import write
from family_report import ROOT, CASES, matches
from rebalance_report import bootstrap

CODE = ROOT.parents[1]
SETUP = ROOT / "selective-short-review.json"
DIR = ROOT / "selective-short-review"
ORIGINAL = ROOT / "late-signals"
PLAN = "07cba735e4a060e7f85500dc6ae2907ea31f255fc9451c5ec7ddba54442d51a0"
NAMES = ("ridge-short", "regime-half")
SCENES = ("regular", "pressure")
TITLES = read(SETUP)["design"]["plans"]
PAIRS = ((3, 0), (3, 4), (3, 1), (3, 2), (2, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0))
COLS = ["策略", "启动", "延迟"]
ALL = COLS + ["版本"]


def load(year, omit, tier, sources):
    key = f"{tier}-{year}-{omit}"
    work = DIR / key
    receipt = work / "manifest.json"
    journal = read(receipt)
    sources[key] = digest(receipt)
    assert journal["source"] == PLAN == digest(SETUP)
    assert journal["program"] == digest(CODE / "selective_paths.py") and journal["algorithm"] == digest(
        CODE / "short_target.py"
    )
    assert all(digest(work / f) == h for f, h in journal["files"].items())

    def data(name):
        return pd.read_csv(work / (name + ".csv"))

    a = data("paths")
    orders = data("orders")
    signals = data("isolated")
    controls = data("control")
    failed = data("failed")
    n = 18 if tier == "regular" else 12
    assert len(a) + len(failed) == 18 * n and len(a) == journal["n"] and len(failed) == journal["missing"]
    assert (
        len(controls) == n * 2 and controls.净值误差.max() < 1.0e-6 and controls.成本差.abs().max() < 1.0e-6
    )
    assert not a.duplicated(ALL).any() and not orders.duplicated(ALL + ["周期起点"]).any()
    assert (orders.周期起点 < orders.时间).all()
    assert len(orders) == a.提交数.sum()
    fills = orders[(orders.强制调整 == 0) & (orders.成交笔数 > 0)]
    assert len(fills) == a.实际调仓数.sum()
    matches(a.减仓额.sum(), fills.减少多头.sum() + fills.减少空头.sum())
    assert (fills[fills.版本 != 1].减少多头.abs() < 1.0e-7).all()
    assert not signals.duplicated(COLS + ["时间", "分组号"]).any()
    assert len(signals[signals.分组号 == 0]) == len(signals[signals.分组号 == 1])
    assert (signals[signals.分组号 == 0].实际小时 == 1).all()
    assert (signals[signals.分组号 == 1].实际小时 == signals[signals.分组号 == 1].至下次调仓时长).all()
    m = signals[signals.分组号 == 2]
    assert (m.实际小时 == m.至下次调仓时长 + 1).all()
    matches(signals.定向增量 - signals.分散增量, signals.相对分散)
    matches(
        signals[["相对持仓定向价格影响", "成本影响", "资金费影响", "预计平仓支出影响"]].sum(1),
        signals.定向增量,
    )
    check = (signals.金额差率 <= 0.01) & (signals.成交定向 > 1.0e-8) & (signals.成交分散 > 1.0e-8)
    assert np.array_equal(check.astype(int), signals.金额可比)
    with np.load(work / "series.npz", allow_pickle=False) as z:
        net = z["net"]
    assert len(net) == len(a) and (a.小时 == net.shape[1]).all() and np.isfinite(net).all()
    matches(net.mean(1), a.每小时)
    matches(net.sum(1), a.净收益)
    matches(net.min(1), a.最差小时)
    matches(net.reshape(len(net), -1, 24).sum(2).min(1), a.最差日)
    nav = 10000 + np.column_stack([np.zeros(len(net)), net.cumsum(1)])
    matches(100.0 * (1.0 - nav / np.maximum.accumulate(nav, axis=1)).max(1), a.回撤)
    prev = ORIGINAL / key
    assert all(digest(prev / k) == v for k, v in read(prev / "registry.json")["files"].items())
    before = pd.read_csv(prev / "profiles.csv")
    with np.load(prev / "pnl.npz", allow_pickle=False) as z:
        original = z["pnl"]
    controls = before[before.版本 == 0].sort_values(COLS)
    baseline = a[a.版本 == 0].sort_values(COLS)
    assert np.array_equal(baseline[COLS].values, controls[COLS].values)
    matches(original[controls.index], net[baseline.index])
    matches(controls.成本, baseline.成本)
    matches(controls.成交数, baseline.成交数)
    return a, net, fills, signals, failed


def evaluate(year, omit, tier, sources):
    rows, net, trades, cases, gaps = load(year, omit, tier, sources)
    if len(gaps):
        return {}, [], [], [], [], gaps.values.tolist()
    frame = {}
    annual = []
    pairs = []
    origins = []
    attribution = []
    for uid in NAMES:
        current = rows[rows.策略 == uid]
        original = current[current.版本 == 0].sort_values(COLS)
        for arm, label in enumerate(TITLES):
            a = current[current.版本 == arm].sort_values(COLS)
            assert np.array_equal(original[COLS].values, a[COLS].values)
            frame[uid, arm] = net[a.index].mean(0)
            n = net.shape[1]
            events = trades[(trades.策略 == uid) & (trades.版本 == arm)]
            assert len(events) == a.实际调仓数.sum()
            annual.append(
                [
                    year,
                    omit,
                    tier,
                    uid,
                    arm,
                    label,
                    n,
                    len(a),
                    a.每小时.mean(),
                    a.每小时.min(),
                    a.回撤.max(),
                    a.最差日.min(),
                    a.最差小时.min(),
                    a.成本.mean() / n,
                    a.资金费.mean() / n,
                    a.总换手.mean() / n,
                    a.平均持仓.mean(),
                    a.实际调仓数.mean(),
                    events.时间.nunique(),
                    a.部分成交.sum(),
                    a.未成交.sum(),
                ]
            )
        for x, z in PAIRS:
            m = current[current.版本 == x].sort_values(COLS)
            c = current[current.版本 == z].sort_values(COLS)
            left = net[m.index]
            right = net[c.index]
            diff = left - right
            avoided = (np.minimum(left, 0) - np.minimum(right, 0)).mean()
            missed = (np.maximum(right, 0) - np.maximum(left, 0)).mean()
            matches(avoided - missed, diff.mean())
            pos = diff.mean(0)
            high = np.sort(pos)[-5:].sum()
            tails = (pos.sum() - high) / len(pos)
            pairs.append(
                [
                    year,
                    omit,
                    tier,
                    uid,
                    x,
                    z,
                    n,
                    diff.mean(),
                    (diff.sum(1) > 1.0e-7).sum(),
                    len(diff),
                    m.回撤.max() - c.回撤.max(),
                    m.最差日.min() - c.最差日.min(),
                    avoided,
                    missed,
                    (m.成本.mean() - c.成本.mean()) / n,
                    (m.资金费.mean() - c.资金费.mean()) / n,
                    tails,
                ]
            )
        scope = cases[cases.策略 == uid]
        for clock in (0, 1, 2):
            complete = scope[scope.分组号 == clock]
            for label, records in (("全部", complete), ("金额相当", complete[complete.金额可比 == 1])):
                if records.empty:
                    continue
                by_time = records.groupby("时间").mean(numeric_only=True)
                origins.append(
                    [
                        year,
                        omit,
                        tier,
                        uid,
                        clock,
                        label,
                        len(records),
                        len(by_time),
                        by_time.定向增量.mean(),
                        by_time.分散增量.mean(),
                        by_time.相对分散.mean(),
                        (by_time.定向增量 > 1e-7).sum(),
                        (by_time.相对分散 > 1e-7).sum(),
                        by_time.成本影响.mean(),
                        by_time.预计平仓支出影响.mean(),
                        by_time.持仓差.mean(),
                    ]
                )
            individual = complete[(complete.金额可比 == 1) & ~complete.目标币.str.contains(",", regex=False)]
            for asset, group in individual.groupby("目标币"):
                value = group.groupby("时间").mean(numeric_only=True)
                attribution.append(
                    [
                        year,
                        omit,
                        tier,
                        uid,
                        clock,
                        asset,
                        len(value),
                        value.定向增量.sum(),
                        value.相对分散.sum(),
                    ]
                )
    return frame, annual, pairs, origins, attribution, []


def save(key, cols, values):
    def normalized(x):
        if isinstance(x, (float, np.floating)):
            assert math.isfinite(x)
            return round(float(x), 9) or 0.0
        return x

    path = DIR / (key + ".csv")
    fields = cols.split()
    assert all(len(r) == len(fields) for r in values)
    write(path, fields, [[normalized(x) for x in row] for row in values])
    return path.name, digest(path)


def main():
    sources = {}
    outcomes = {}
    years = []
    events = []
    attribution = []
    comparison = []
    gaps = []
    for y, o in CASES:
        for tier in SCENES:
            ref = y, o, tier
            ledger, yearly, pair, origin, assets, failed = evaluate(*ref, sources)
            outcomes[ref] = ledger
            years += yearly
            comparison += pair
            events += origin
            attribution += assets
            gaps += failed
    columns = "年 递补 情景 策略 版本 方案 小时 路径 每小时 最低路径 回撤 最差日 最差小时 每小时成本 每小时资金费 每小时换手 平均持仓 实际次数 整点数 部分成交 未成交"
    raw = "年 递补 情景 策略 版本 对照 小时 每小时增量 改善路径 路径 回撤差 最差日差 减亏 少赚 成本差 资金费差 各年扣五个最高增量小时"
    evidence = "年 递补 情景 策略 观察点 对照 样本数 整点数 定向均值 分散均值 选择增量 定向改善 选择改善 成本影响 预计平仓支出影响 持仓差"
    coins = "年 递补 情景 策略 观察点 合约 同合约整点数 相对持有合计 相对分散合计"
    outputs = {
        "annual": (columns, years),
        "pairs": (raw, comparison),
        "episodes": (evidence, events),
        "instruments": (coins, attribution),
        "missing": ("年 递补 情景 策略 启动 延迟 版本 原因", gaps),
    }
    summary = []
    contrasts = []
    focused = []
    concentration = []
    accepted = []
    if not gaps:
        details = pd.DataFrame(years, columns=columns.split())
        pairs = pd.DataFrame(comparison, columns=raw.split())
        segments = pd.DataFrame(events, columns=evidence.split())
        assets = pd.DataFrame(attribution, columns=coins.split())
        for tier in SCENES:
            for name in NAMES:

                def subset(d):
                    return d[(d.策略 == name) & (d.情景 == tier) & (d.递补 == 0)]

                report = subset(details)
                compare = subset(pairs)
                for k, title in enumerate(TITLES):
                    data = report[report.版本 == k]
                    assert len(data) == 4 and data.小时.sum() == 34896

                    def avg(z):
                        return np.average(data[z], weights=data.小时)

                    summary.append(
                        [
                            tier,
                            name,
                            k,
                            title,
                            avg("每小时"),
                            data.回撤.max(),
                            data.最差日.min(),
                            data.最差小时.min(),
                            data.每小时.min(),
                            data.最低路径.min(),
                            avg("每小时成本"),
                            avg("每小时换手"),
                            avg("平均持仓"),
                            data.实际次数.sum(),
                            data.整点数.sum(),
                        ]
                    )
                blocks = []
                for year in range(2023, 2027):
                    d = outcomes[year, 0, tier]
                    value = np.stack([d[name, 0] * 0] + [d[name, x] - d[name, y] for x, y in PAIRS])
                    blocks.append(value.reshape(len(value), -1, 24).sum(2))
                for (x, y), band in zip(PAIRS, bootstrap(blocks, 28)[1:], strict=True):
                    records = compare[(compare.版本 == x) & (compare.对照 == y)]

                    def weighted(v):
                        return np.average(records[v], weights=records.小时)

                    avg_gain = weighted("每小时增量")
                    matches(avg_gain, band[0])
                    left = report[report.版本 == x]
                    right = report[report.版本 == y]
                    gap = left.回撤.max() - right.回撤.max()
                    worst = left.最差日.min() - right.最差日.min()
                    pos = int((records.每小时增量 > 1e-8).sum())
                    reserve = outcomes[2026, 1, tier]
                    test = (reserve[name, x] - reserve[name, y]).mean()
                    trimmed = weighted("各年扣五个最高增量小时")
                    contrasts.append(
                        [
                            tier,
                            name,
                            x,
                            y,
                            avg_gain,
                            pos,
                            test,
                            gap,
                            worst,
                            *band[1:],
                            records.改善路径.sum(),
                            records.路径.sum(),
                            weighted("减亏"),
                            weighted("少赚"),
                            weighted("成本差"),
                            weighted("资金费差"),
                            trimmed,
                        ]
                    )
                    if x == 3 and y in (0, 4):
                        good = bool(
                            avg_gain > 1.0e-8
                            and (
                                y == 4 or (pos >= 3 and test > 1.0e-8 and gap <= 1.0 + 1.0e-8 and trimmed > 0)
                            )
                        )
                        accepted.append([tier, name, x, y, int(good)])
                for (stage, match), block in subset(segments).groupby(["观察点", "对照"]):
                    expected = ["定向均值", "分散均值", "选择增量", "成本影响", "预计平仓支出影响", "持仓差"]
                    focused.append(
                        [
                            tier,
                            name,
                            stage,
                            match,
                            block.样本数.sum(),
                            block.整点数.sum(),
                            *[np.average(block[c], weights=block.整点数) for c in expected],
                            block.定向改善.sum(),
                            block.选择改善.sum(),
                        ]
                    )
                for stage, block in subset(assets).groupby("观察点"):
                    grouped = block.groupby("合约")[["相对持有合计", "相对分散合计"]].sum()
                    for key in grouped.columns:
                        vals = grouped[key]
                        concentration.append(
                            [
                                tier,
                                name,
                                stage,
                                key,
                                len(vals),
                                vals.idxmax(),
                                vals.max(),
                                vals.sum(),
                                vals.sum() - vals.max(),
                                float(vals.get("EVAAUSDT", 0)),
                                vals.sum() - float(vals.get("EVAAUSDT", 0)),
                            ]
                        )
    outputs["summary"] = (
        "情景 策略 版本 方案 每小时 回撤 最差日 最差小时 最差年 最差路径 每小时成本 每小时成交额 平均名义仓位 平均调整数 整点数",
        summary,
    )
    outputs["contrasts"] = (
        "情景 策略 版本 对照 每小时增量 改善年 递补增量 最大回撤差 最差日差 分组下界 分组上界 多重比较下界 改善路径 路径 减亏 少赚 成本差 资金费差 各年扣五个最高增量小时",
        contrasts,
    )
    outputs["isolated"] = (
        "情景 策略 观察点 范围 路径事件数 整点数 定向均值 分散均值 选择增量 成本影响 退出估值影响 持仓绝对差 定向改善 选择改善",
        focused,
    )
    outputs["concentration"] = (
        "情景 策略 观察点 对比 合约数 最佳合约 最佳增量 总增量 扣除最佳合约 EVAA增量 扣除EVAA",
        concentration,
    )
    outputs["screen"] = ("情景 策略 版本 对照 数值条件满足", accepted)
    files = dict(save(tag, *v) for tag, v in outputs.items())
    qualified = [
        name for name in NAMES if len(accepted) == 8 and all(row[-1] for row in accepted if row[1] == name)
    ]
    frozen(
        DIR / "checked.json",
        dict(
            plan=PLAN,
            script=digest(Path(__file__)),
            records=sources,
            files=files,
            failed=len(gaps),
            numeric=qualified,
            method="单次研究按同一整点内同一策略等权比较。集中度示例只比较单一合约触发时的局部结果，优先以完整账户的逐小时净收益作决策。数值通过后仍需独立检查集中情况。",
        ),
    )
    print(len(years), len(gaps), qualified)
    print([r[:7] for r in summary if r[2] in (0, 3, 4)])
    print([r[:10] for r in contrasts if r[2] == 3 and r[3] in (0, 4)])


if __name__ == "__main__":
    main()
