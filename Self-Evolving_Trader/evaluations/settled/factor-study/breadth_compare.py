from __future__ import annotations
import math
from statistics import median
from pathlib import Path
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.live_table import write
from sim.regime_observation import digest
from family_report import ROOT, CASES, matches
from rebalance_report import bootstrap

CODE = ROOT.parents[1]
DIR = ROOT / "breadth-memory"
KEY = "6f4c3bc4336fb600f86c7a5c90d6c6e1358ee9c08af39fbde6148a6153e5a876"
SPEC = ROOT / "breadth-memory.json"
CASES_USED = [(2022, 0), *CASES]
COMPARE = [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (5, 1), (5, 6), (6, 0), (1, 3)]
TIER = ("regular", "pressure")
CLOCK = 3600


def records(frame, orders):
    report = []
    for (phase, lag), data in frame.groupby(["启动", "延迟"]):
        seen = []
        signals = []
        for row in data.sort_values("时间").itertuples():
            t = int(row.时间)
            assert min(row.上涨一, row.上涨二, row.上涨三) >= 14 and row.买方 >= 11
            recent = [e for e in seen if e[0] + 6 * CLOCK <= t][-12:]
            assert len(recent) == row.既往数
            if recent:
                assert recent[-1][0] + 5 * CLOCK == int(row.最近到期) <= t - CLOCK
            else:
                assert pd.isna(row.最近到期)
            delta = row.动作1五小时 - row.动作0五小时
            control = row.动作1五小时 - row.动作3五小时
            assert abs(delta - row.净差) < 1e-6 and abs(control - row.相对分散) < 1e-6
            good = min(row.动作1金额, row.动作3金额) > 1e-8 and abs(row.动作3金额 / row.动作1金额 - 1) <= 0.01
            assert good == bool(row.可比)
            accepted = False
            if recent:
                edge = [r[1] for r in recent]
                chosen = [r[2] for r in recent]
                stats = [
                    math.fsum(edge) / len(edge),
                    median(edge),
                    math.fsum(chosen) / len(chosen),
                    median(chosen),
                ]
                assert (
                    max(
                        abs(a - b)
                        for a, b in zip(
                            stats,
                            [row.相对维持平均, row.相对维持中位, row.相对分散平均, row.相对分散中位],
                            strict=True,
                        )
                    )
                    < 1e-6
                )
                accepted = len(edge) >= 4 and min(stats) > 1.0e-7
            assert int(accepted) == row.通过
            if good:
                seen.append((t, delta, control))
            if accepted:
                signals.append(t)
            first = row.动作1首小时 - row.动作0首小时
            third = row.动作1三小时 - row.动作0三小时
            report.append(
                [
                    row.年,
                    row.递补,
                    row.费用,
                    phase,
                    lag,
                    t,
                    row.既往数,
                    row.可比,
                    row.通过,
                    first,
                    third,
                    delta,
                    control,
                    int(first * delta < 0),
                    row.动作1成本 - row.动作0成本,
                    row.动作1资金费 - row.动作0资金费,
                ]
            )
        for version in (5, 6):
            actual = orders[(orders.启动 == phase) & (orders.延迟 == lag) & (orders.版本 == version)]
            assert sorted(actual.时间) == signals
    return report


def load_year(y, o, tier, receipts):
    name = f"{tier}-{y}-{o}"
    directory = DIR / name
    receipt = directory / "receipt.json"
    manifest = read(receipt)
    assert manifest["plan"] == digest(SPEC) == KEY
    assert manifest["source"] == digest(CODE / "breadth_memory.py") and manifest["part"] == digest(
        CODE / "breadth_segment.py"
    )
    assert all(digest(directory / f) == h for f, h in manifest["files"].items())
    receipts[name] = digest(receipt)

    def get(stem):
        return pd.read_csv(directory / (stem + ".csv"))

    raw = get("results")
    issues = get("failures")
    controls = get("control")
    breadth = get("coverage")
    evidence = get("events")
    orders = get("orders")
    n = 18 if tier == "regular" else 12
    assert (
        len(raw) == manifest["trials"]
        and len(issues) == manifest["failed"]
        and len(raw) + len(issues) == 7 * n
    )
    assert len(controls) == n and controls.最大差异.max() < 1.0e-6 and controls.成本差异.max() < 1.0e-6
    assert len(breadth) == 6 and not raw.duplicated(["启动", "延迟", "版本"]).any()
    assert (
        not evidence.duplicated(["时间", "启动", "延迟"]).any()
        and not orders.duplicated(["时间", "启动", "延迟", "版本"]).any()
    )
    assert (orders.实际额 <= orders.计划额 + 1e-5).all()
    with np.load(directory / "hours.npz", allow_pickle=False) as bag:
        values = bag["net"]
    assert len(values) == len(raw) and np.isfinite(values).all()
    assert (raw.小时 == values.shape[1]).all()
    matches(values.sum(1), raw.净收益)
    matches(values.mean(1), raw.每小时)
    matches(values.min(1), raw.最差小时)
    matches(values.reshape(len(values), -1, 24).sum(2).min(1), raw.最差日)
    wealth = 10000 + np.column_stack([np.zeros(len(values)), values.cumsum(1)])
    matches(100 * (1 - wealth / np.maximum.accumulate(wealth, axis=1)).max(1), raw.回撤)
    baseline = raw[raw.版本 == 0].sort_values(["启动", "延迟"])
    older = ROOT / "net-positions-budget" / name
    registry = older / "manifest.json"
    assert all(digest(older / k) == v for k, v in read(registry)["files"].items())
    registry_table = pd.read_csv(older / "table.csv")
    prior = registry_table[registry_table.版本 == 7].sort_values(["起点", "延迟"])
    assert np.array_equal(prior[["起点", "延迟"]].values, baseline[["启动", "延迟"]].values)
    with np.load(older / "series.npz", allow_pickle=False) as data:
        matches(values[baseline.index], data["net"][prior.index])
    matches(prior.交易成本, baseline.交易总成本)
    matches(prior.成交数, baseline.成交数)
    ticks = records(evidence, orders) if len(issues) == 0 else []
    if len(issues):
        return [], [], ticks, issues.values.tolist(), {}, []
    choices = read(SPEC)["design"]["arms"]
    final = []
    contrasts = []
    hourly = {}
    datasets = {}
    detail = []
    for arm, title in enumerate(choices):
        rows = raw[raw.版本 == arm].sort_values(["启动", "延迟"])
        assert len(rows) == n
        assert np.array_equal(rows[["启动", "延迟"]].values, baseline[["启动", "延迟"]].values)
        knots = values[rows.index]
        hourly[arm] = knots.mean(0)
        datasets[arm] = rows
        orders_arm = orders[orders.版本 == arm]
        eligible = orders_arm[
            (orders_arm.方向符合 == 1) & (orders_arm.风控覆盖 == 0) & (orders_arm.实际额 > 1.0e-8)
        ]
        assert len(eligible) == rows.实际干预.sum()
        assert abs(eligible.实际额.sum() - rows.干预名义额.sum()) < 1.0e-6
        final.append(
            [
                y,
                o,
                tier,
                arm,
                title,
                n,
                knots.shape[1],
                knots.mean(),
                rows.每小时.min(),
                rows.每小时.max(),
                rows.回撤.max(),
                rows.最差日.min(),
                rows.最差小时.min(),
                rows.交易总成本.mean() / knots.shape[1],
                rows.资金费支出.mean() / knots.shape[1],
                rows.调整总额.mean() / knots.shape[1],
                rows.实际干预.mean(),
                rows.干预名义额.mean(),
                len(eligible),
                eligible.时间.nunique(),
                rows.平均持仓.mean(),
                rows.未成交.sum(),
                rows.部分成交.sum(),
            ]
        )
    for arm, cmp in COMPARE:
        label = [y, o, tier, arm, cmp]
        left, right = datasets[arm], datasets[cmp]
        gains = values[left.index] - values[right.index]
        changes = hourly[arm] - hourly[cmp]
        matches(changes, gains.mean(0))
        fees = (left.交易总成本.mean() - right.交易总成本.mean()) / len(changes)
        fund = (left.资金费支出.mean() - right.资金费支出.mean()) / len(changes)
        by_id = gains.sum(1)
        revised = gains.reshape(n, -1, 24).sum(2)
        actual = values[left.index].reshape(n, -1, 24).sum(2)
        old = values[right.index].reshape(n, -1, 24).sum(2)
        avoid = (np.minimum(actual, 0) - np.minimum(old, 0)).sum() / gains.size
        missed = (np.maximum(old, 0) - np.maximum(actual, 0)).sum() / gains.size
        matches(avoid - missed, changes.mean())
        contrasts.append(
            [
                *label,
                len(changes),
                changes.mean(),
                int((by_id > 1.0e-6).sum()),
                n,
                left.回撤.max() - right.回撤.max(),
                left.最差日.min() - right.最差日.min(),
                fees,
                fund,
                changes.mean() + fees + fund,
                avoid,
                missed,
                (revised.mean(0) > 1.0e-7).sum(),
                (revised.mean(0) < -1.0e-7).sum(),
                int((abs(by_id) < 1.0e-6).sum()),
            ]
        )
        for i, (phase, lag) in enumerate(left[["启动", "延迟"]].values):
            delta = gains[i]
            tag = [*label, phase, lag]
            if (arm, cmp) not in [(1, 0), (5, 0), (5, 6)]:
                continue
            branch = evidence[(evidence.启动 == phase) & (evidence.延迟 == lag)]
            if arm == 5:
                branch = branch[branch.通过 == 1]
            net = branch.净差 if cmp == 0 else branch.相对分散
            local = net.sum()
            started = int(pd.Timestamp(f"{y}-01-01", tz="UTC").timestamp())
            flag = np.zeros(len(delta), dtype=bool)
            for when in branch.时间:
                j = (int(when) - started) // CLOCK
                assert 0 <= j <= len(flag) - 5 and not np.any(flag[j : j + 5])
                flag[j : j + 5] = True
            detail.append(
                [
                    *tag,
                    len(delta),
                    len(net),
                    local,
                    delta[flag].sum(),
                    delta[~flag].sum(),
                    delta.sum(),
                    delta.mean(),
                ]
            )
    return final, contrasts, ticks, [], hourly, detail


def save(name, heading, rows):
    def value(x):
        if isinstance(x, (float, np.floating)):
            assert math.isfinite(x)
            return round(float(x), 9) or 0.0
        return x

    columns = heading.split()
    assert all(len(z) == len(columns) for z in rows)
    target = DIR / (name + ".csv")
    write(target, columns, [[value(v) for v in r] for r in rows])
    return target.name, digest(target)


def main():
    annual = []
    effects = []
    cases = []
    fail = []
    memories = []
    seals = {}
    all_rows = {}
    for y, o in CASES_USED:
        for tier in TIER:
            a, b, c, d, h, persisted = load_year(y, o, tier, seals)
            annual.extend(a)
            effects.extend(b)
            cases.extend(c)
            fail.extend(d)
            memories.extend(persisted)
            all_rows[y, o, tier] = h
    table = {}
    table["annual"] = (
        "年 递补 费用 版本 方案 路径 小时 每小时 最差路径 最佳路径 最大回撤 最差日 最差小时 单位成本 单位资金费 单位成交额 干预次数均值 干预名义额均值 干预次数 触发整点数 平均敞口 未成交 部分成交",
        annual,
    )
    table["effects"] = (
        "年 递补 费用 版本 对照 小时 每小时增量 改善路径 总路径 最大回撤差 最差日差 交易成本差 资金费差 价格收益差 日亏损减少 日盈利减少 改善天数 恶化天数 持平路径",
        effects,
    )
    table["cases"] = (
        "年 递补 费用 启动 延迟 时点 经验数 金额可比 是否通过 减半首小时增量 减半三小时增量 减半五小时增量 对比分散增量 首小时与五小时异号 成本差 资金费差",
        cases,
    )
    table["failed"] = ("年 递补 费用 启动 延迟 版本 原因", fail)
    table["persistence"] = (
        "年 递补 费用 版本 对照 启动 延迟 小时 触发数 单次差额合计 实际窗口内变化 窗口外变化 持续账户净增量 每小时净增量",
        memories,
    )
    summary = []
    matches_all = []
    contrasts = []
    gate = []
    if not fail:
        group = pd.DataFrame(annual, columns=table["annual"][0].split())
        compare = pd.DataFrame(effects, columns=table["effects"][0].split())
        seen = pd.DataFrame(cases, columns=table["cases"][0].split())
        for tier in TIER:
            starts = seen[(seen.费用 == tier) & (seen.年 > 2022) & (seen.递补 == 0)]
            for code in range(7):
                subset = group[
                    (group.费用 == tier) & (group.版本 == code) & (group.年 > 2022) & (group.递补 == 0)
                ].sort_values("年")
                assert len(subset) == 4
                parts = np.concatenate([all_rows[y, 0, tier][code] for y in range(2023, 2027)])

                def avg(key):
                    return np.average(subset[key], weights=subset.小时)

                matches(avg("每小时"), parts.mean())
                summary.append(
                    [
                        tier,
                        code,
                        subset.方案.iloc[0],
                        len(parts),
                        parts.mean(),
                        subset.最大回撤.max(),
                        subset.最差日.min(),
                        subset.最差小时.min(),
                        avg("单位成本"),
                        avg("单位资金费"),
                        avg("单位成交额"),
                        subset.干预次数均值.sum(),
                        subset.触发整点数.sum(),
                    ]
                )
            for kind, events in (
                ("全部触发", starts),
                ("既往不足四次", starts[starts.经验数 < 4]),
                ("经验不支持", starts[(starts.经验数 >= 4) & (starts.是否通过 == 0)]),
                ("经验支持", starts[starts.是否通过 == 1]),
            ):
                if not len(events):
                    continue
                average = events.groupby("时点", sort=True).mean(numeric_only=True)
                width = 0
                next_time = 0
                for start in average.index:
                    if start >= next_time:
                        width += 1
                        next_time = start + 5 * CLOCK
                matches_all.append(
                    [
                        tier,
                        kind,
                        len(events),
                        len(average),
                        width,
                        events.金额可比.sum(),
                        average.减半首小时增量.mean(),
                        average.减半三小时增量.mean(),
                        average.减半五小时增量.mean(),
                        average.对比分散增量.mean(),
                        (average.减半五小时增量 > 1.0e-7).sum(),
                        (average.减半五小时增量 < -1.0e-7).sum(),
                        (average.减半首小时增量 * average.减半五小时增量 < 0).sum(),
                    ]
                )
            sections = []
            for y in range(2023, 2027):
                d = all_rows[y, 0, tier]
                series = np.stack([d[0] * 0] + [d[a] - d[b] for a, b in COMPARE])
                sections.append(series.reshape(len(series), -1, 24).sum(-1))
            stats = bootstrap(sections, 28)[1:]
            for (a, b), stat in zip(COMPARE, stats, strict=True):
                data = compare[(compare.版本 == a) & (compare.对照 == b) & (compare.费用 == tier)]
                valid = data[(data.年 >= 2023) & (data.递补 == 0)]
                value = np.average(valid.每小时增量, weights=valid.小时)
                matches(value, stat[0])
                positive = int((valid.每小时增量 > 1.0e-8).sum())
                alt = float(data[data.递补 == 1].每小时增量.iloc[0])
                stress = float(data[data.年 == 2022].每小时增量.iloc[0])
                risk = valid.最大回撤差.max()
                costs = np.average(valid.交易成本差, weights=valid.小时)
                fund = np.average(valid.资金费差, weights=valid.小时)
                avoid = np.average(valid.日亏损减少, weights=valid.小时)
                missed = np.average(valid.日盈利减少, weights=valid.小时)
                row = [tier, a, b, value, positive, risk, alt, stress, *stat[1:], costs, fund, avoid, missed]
                contrasts.append(row)
                if a == 5:
                    meets = value > 1.0e-8 and (b != 0 or (positive >= 3 and risk <= 1 and alt > 1.0e-8))
                    gate.append([tier, a, b, int(meets)])
    table["total"] = (
        "费用 版本 方案 小时 每小时 最大回撤 最差日 最差小时 每小时成本 每小时资金费 每小时成交额 平均干预数 触发整点数",
        summary,
    )
    table["scenes"] = (
        "费用 情形 路径事件数 触发整点数 不重叠五小时窗口 可比记录数 首小时增量 三小时增量 五小时增量 相对分散增量 五小时改善 五小时恶化 首末异号",
        matches_all,
    )
    table["difference"] = (
        "费用 版本 对照 每小时净增量 改善年 最大年度回撤差 递补增量 早期压力年增量 分段下界 分段上界 多重比较下界 每小时额外成本 每小时额外资金费 每小时日亏损减少 每小时日盈利减少",
        contrasts,
    )
    table["screen"] = ("费用 版本 对照 达标", gate)
    proof = dict(save(name, *v) for name, v in table.items())
    accept = len(gate) == 6 and all(r[3] for r in gate)
    frozen(
        DIR / "review.json",
        dict(
            code=digest(Path(__file__)),
            design=KEY,
            evidence=seals,
            accepted=accept,
            tables=proof,
            failures=len(fail),
            method="同一整点的启动和延迟先等权，再以年度内连续28日为区间重采样。四年汇总按实际小时加权。此处经验来自独立回放的过去事件，评估实用价值时保留持续模拟的仓位和成本。",
        ),
    )
    print("复核", len(annual), len(cases), len(fail), accept)
    for r in summary:
        print(r[:6], r[-2:])
    for r in contrasts:
        if r[1] == 5:
            print(r[:11])


if __name__ == "__main__":
    main()
