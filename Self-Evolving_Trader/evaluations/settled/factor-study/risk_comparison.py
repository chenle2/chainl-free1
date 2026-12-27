from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from family_report import ROOT, CASES, matches
from rebalance_report import bootstrap

CODE = ROOT.parents[1]
HOME = ROOT / "planned-volatility"
TARGET = ROOT / "planned-volatility.json"
SOURCE = ROOT / "net-positions-budget"
KEY = "ff4cd7ce36edfad1da68b75cb114b9efc575a7a399ccb01d553cd383adc9c361"
SPEC = read(TARGET)["design"]
LABEL = SPEC["rules"]
MODELS = SPEC["models"]
TIERS = ["regular", "pressure"]
COLS = ["起点", "延迟"]
ATTR = "方向贡献 选币贡献 仓位贡献 成本影响 资金费影响 退出准备影响".split()
SEG = "方向 选币 分配 成本 资金费 平仓准备".split()
RANGES = ["本月尚未交易", "数据不足", "至多5", "大于5至10", "大于10至20", "超过20"]
PAIRS = [(1, 0), (1, 2), (1, 3), (4, 0), (5, 0), (6, 0), (7, 0), (1, 6), (1, 7)]
CLOCK = 3600


def confirm(group):
    t = group.时间.to_numpy()
    assert np.all(np.diff(t) >= 6 * CLOCK) and np.all(group.截止 == t - CLOCK)
    assert np.isfinite(group[["短期波动", "长期波动", "主波动", "双期限"]]).all().all()
    matches(np.maximum(group.短期波动, group.长期波动), group.主波动)
    assert (group.总目标.abs() <= group.上限 * 0.98 + 1.0e-6).all() and (
        group.净目标.abs() <= group.总目标 + 1.0e-6
    ).all()
    assert (group.原比例 == 1).all()
    for value, goal, scale in (
        ("主波动", 10.0, "双期限"),
        ("短期波动", 10.0, "短期"),
        ("长期波动", 10.0, "长期"),
        ("主波动", 5.0, "低档"),
        ("主波动", 20.0, "高档"),
    ):
        matches(
            np.where(group.资料缺失 == 1, 0.5, goal / np.maximum(goal, group[value].to_numpy())), group[scale]
        )
    earlier = dict(zip(t, group.双期限, strict=True))
    matches([earlier.get(x - 168 * CLOCK, 0.5) for x in t], group.延后一周)
    matches([int(x - 168 * CLOCK in earlier) for x in t], group.七日前可用)
    index = np.searchsorted(t, t - 720 * CLOCK)
    count = np.arange(len(t)) - index
    matches(count, group.历史记录)
    c = np.r_[0.0, group.双期限.to_numpy().cumsum()]
    means = (c[:-1] - c[index]) / np.maximum(1, count)
    matches(np.where(count, means, 0.5), group.先前平均)


def fetch(year, omit, tier, model, witness):
    name = f"{tier}-{year}-{omit}-{model}"
    directory = HOME / name
    receipt = directory / "verified.json"
    files = read(receipt)
    witness[name] = digest(receipt)
    assert files["rule"] == KEY == digest(TARGET) and files["script"] == digest(CODE / "scheduled_risk.py")
    assert files["plan"] == digest(CODE / "volatility_timing.py")
    assert all(digest(directory / f) == v for f, v in files["files"].items())

    def data(stem):
        return pd.read_csv(directory / (stem + ".csv"))

    n = 18 if tier == "regular" else 12
    a = data("accounts")
    b = data("controls")
    m = data("missing")
    time = data("scaling")
    groups = data("risk")
    assert len(a) + len(m) == n * 8 and files["valid"] == len(a) and files["failed"] == len(m)
    assert (
        not a.duplicated(COLS + ["版本"]).any() and not groups.duplicated(COLS + ["版本", "预测档位"]).any()
    )
    assert (
        len(groups) == len(a) * 6
        and len(b) == n
        and (b.最大误差 < 1e-6).all()
        and (b.成本差.abs() < 1e-6).all()
    )
    assert time.起点.nunique() == 6 and not time.duplicated(["起点", "时间"]).any()
    for phase, t in time.groupby("起点"):
        confirm(t.sort_values("时间"))
    with np.load(directory / "series.npz", allow_pickle=False) as z:
        net = z["pnl"]
    assert len(net) == len(a) and (a.总小时 == net.shape[1]).all()
    matches(net.sum(1), a.净收益)
    matches(net.mean(1), a.每小时)
    matches(net.min(1), a.最差小时)
    matches(net.reshape(len(a), -1, 24).sum(2).min(1), a.最差日)
    matches(net.std(axis=1, ddof=1), a.小时标准差)
    matches((net < 0).mean(1), a.负收益占比)
    matches((abs(net) > 10.0).sum(1), a.超十单位时数)
    matches(a[ATTR].sum(1), a.每小时)
    matches(groups[SEG].sum(1), groups.净收益)

    nav = 10000.0 + np.column_stack((np.zeros(len(net)), net.cumsum(axis=1)))
    matches(100.0 * (1.0 - nav / np.maximum.accumulate(nav, axis=1)).max(1), a.最大回撤)
    baseline = SOURCE / f"{tier}-{year}-{omit}"
    assert all(digest(baseline / k) == v for k, v in read(baseline / "manifest.json")["files"].items())
    with np.load(baseline / "series.npz", allow_pickle=False) as bag:
        before = bag["net"]
    records = pd.read_csv(baseline / "table.csv")
    ref = 7 if model == MODELS[0] else 6
    u = records[records.版本 == ref].sort_values(COLS)
    compare = a[a.版本 == 0].sort_values(COLS)
    assert len(u) == len(compare) == n and np.array_equal(u[COLS].values, compare[COLS].values)
    matches(net[compare.index], before[u.index])
    matches(u.交易成本, compare.交易成本)
    matches(u.成交数, compare.成交数)
    return a, groups, time, net, m


def observe(y, o, tier, uid, witness):
    data, bins, time, net, gaps = fetch(y, o, tier, uid, witness)
    if len(gaps):
        return {}, [], [], [], [], gaps.values.tolist()
    base = data[data.版本 == 0].sort_values(COLS)
    curve = {}
    years = []
    risk = []
    pairs = []
    monthly = []
    clocks = pd.date_range(f"{y}-01-01", periods=net.shape[1], freq="h").month
    for arm, title in enumerate(LABEL):
        a = data[data.版本 == arm].sort_values(COLS)
        assert np.array_equal(a[COLS].values, base[COLS].values)
        group = bins[bins.版本 == arm].copy()
        totals = group.groupby(COLS, sort=True).sum(numeric_only=True)
        matches(totals.净收益, a.净收益)
        matches(totals.基准净收益, base.净收益)
        matches(totals.小时, a.总小时)
        matches(totals.总持仓合计 / a.总小时.to_numpy(), a.平均持仓)
        matches(totals[SEG].to_numpy() / a.总小时.to_numpy()[:, None], a[ATTR])
        hourly = net[a.index]
        n = hourly.shape[1]
        curve[arm] = hourly.mean(0)
        score = curve[arm]
        previous = net[base.index]
        delta = hourly - previous
        assert n % 24 == 0 and np.isfinite(hourly).all()
        ratio = a.平均持仓.to_numpy() / base.平均持仓.to_numpy()
        adjusted = hourly - previous * ratio[:, None]
        prefix = [y, o, tier, uid, arm, title]
        years.append(
            [
                *prefix,
                n,
                len(a),
                score.mean(),
                a.每小时.min(),
                a.每小时.max(),
                a.最大回撤.max(),
                a.最差日.min(),
                a.最差小时.min(),
                a.小时标准差.mean(),
                a.平均持仓.mean(),
                a.平均净敞口绝对值.mean(),
                a.交易成本.mean() / n,
                a.资金费净支出.mean() / n,
                a.成交数.mean(),
                a.未成交.sum(),
                a.部分.sum(),
                int((delta.sum(1) > 1.0e-6).sum()),
                adjusted.mean(),
                a.超十单位时数.mean(),
                *a[ATTR].mean().to_list(),
            ]
        )
        for k in range(1, 13):
            subset = hourly[:, clocks == k]
            assert subset.size > 0
            monthly.append(
                [*prefix, k, subset.shape[1], subset.mean(), subset.sum(1).min(), subset.sum(1).max()]
            )
        for bucket, rows in group.groupby("预测档位"):
            assert len(rows) == len(a)
            total = rows.小时.sum()
            effect = rows.净收益.sum() - rows.基准净收益.sum()
            risk.append(
                [
                    *prefix,
                    int(bucket),
                    RANGES[bucket],
                    total / len(a),
                    rows.净收益.mean(),
                    rows.基准净收益.mean(),
                    effect / len(a),
                    effect / total if total else None,
                    rows.总持仓合计.sum() / total if total else None,
                ]
            )
    for trial, comp in PAIRS:
        left = data[data.版本 == trial].sort_values(COLS)
        right = data[data.版本 == comp].sort_values(COLS)
        excess = net[left.index] - net[right.index]
        reduction = (net[left.index].clip(max=0) - net[right.index].clip(max=0)).mean()
        lost = (net[right.index].clip(min=0) - net[left.index].clip(min=0)).mean()
        pieces = left[ATTR].mean() - right[ATTR].mean()
        matches(excess.mean(), reduction - lost)
        matches(excess.mean(), pieces.sum())
        pairs.append(
            [
                y,
                o,
                tier,
                uid,
                trial,
                comp,
                excess.shape[1],
                excess.mean(),
                len(left),
                int((excess.sum(1) > 1e-6).sum()),
                left.最大回撤.max() - right.最大回撤.max(),
                left.最差日.min() - right.最差日.min(),
                reduction,
                lost,
                *pieces.to_list(),
            ]
        )
    return curve, years, risk, pairs, monthly, []


def save(name, fields, values):
    def clean(x):
        if isinstance(x, (float, np.floating)):
            assert math.isfinite(x)
            return round(float(x), 9) or 0.0
        return x

    names = fields.split()
    assert all(len(q) == len(names) for q in values)
    f = HOME / (name + ".csv")
    write(f, names, [[clean(v) for v in row] for row in values])
    return f.name, digest(f)


def main():
    proofs = {}
    signals = []
    account = []
    yearly = []
    months = []
    all_paths = {}
    missing = []
    for y, o in [*CASES, (2022, 0)]:
        for tier in TIERS:
            for name in MODELS:
                paths, entries, groups, compare, periods, failed = observe(y, o, tier, name, proofs)
                all_paths[y, o, tier, name] = paths
                account.extend(entries)
                signals.extend(groups)
                yearly.extend(compare)
                months.extend(periods)
                missing.extend(failed)
    base = "年 递补 费用 策略 版本 说明 "
    annual = (
        base
        + "小时 路径 每小时 最差路径 最佳路径 最大回撤 最差日 最差小时 波动 平均持仓 平均净持仓绝对值 每小时成本 每小时资金费 成交数 未成交 部分成交 改善路径 事后等持仓额增量 绝对损益超10时数 "
        + " ".join(ATTR)
    )
    pair = "年 递补 费用 策略 版本 对照 小时 每小时差 路径 改善路径 风险差 最差日差 减亏 少赚 " + " ".join(
        ATTR
    )
    r = base + "档位 状态 总时长 净收益 原净收益 变化 每小时增量 实际总敞口"
    month = base + "月 时数 每小时 最差起点合计 最佳起点合计"
    rows = []
    changes = []
    by_risk = []
    gate = []
    if not missing:
        summary = pd.DataFrame(account, columns=annual.split())
        matchup = pd.DataFrame(yearly, columns=pair.split())
        buckets = pd.DataFrame(signals, columns=r.split())
        sub = pd.DataFrame(months, columns=month.split())
        for tier in TIERS:
            for strategy in MODELS:

                def core(data):
                    return data[
                        (data.年 > 2022) & (data.递补 == 0) & (data.费用 == tier) & (data.策略 == strategy)
                    ]

                selected = core(summary)
                areas = core(buckets)
                events = core(matchup)
                steps = core(sub)
                for arm, label in enumerate(LABEL):
                    temp = selected[selected.版本 == arm]
                    span = steps[steps.版本 == arm]
                    assert len(temp) == 4 and temp.小时.sum() == 34896 and len(span) == 48

                    def weighted(k):
                        return np.average(temp[k], weights=temp.小时)

                    mark = [tier, strategy, arm, label]
                    rows.append(
                        [
                            *mark,
                            weighted("每小时"),
                            temp.最大回撤.max(),
                            temp.最差日.min(),
                            temp.最差小时.min(),
                            weighted("波动"),
                            weighted("平均持仓"),
                            weighted("平均净持仓绝对值"),
                            weighted("每小时成本"),
                            weighted("每小时资金费"),
                            weighted("事后等持仓额增量"),
                            temp.改善路径.sum(),
                            temp.路径.sum(),
                            (span.每小时 > 0).sum(),
                            temp.每小时.min(),
                            temp.最差路径.min(),
                            temp.绝对损益超10时数.sum(),
                        ]
                    )
                    current = areas[areas.版本 == arm]
                    for group, title in enumerate(RANGES):
                        group_data = current[current.档位 == group]
                        count = group_data.总时长.sum()
                        if not count:
                            continue
                        by_risk.append(
                            [
                                *mark,
                                group,
                                title,
                                count,
                                group_data.变化.sum() / count,
                                group_data.变化.sum(),
                                group_data.原净收益.sum() / count,
                                group_data.净收益.sum() / count,
                            ]
                        )
                by_year = []
                for y in range(2023, 2027):
                    matrix = all_paths[y, 0, tier, strategy]
                    tmp = np.stack([matrix[0] * 0] + [matrix[m] - matrix[n] for m, n in PAIRS])
                    by_year.append(tmp.reshape(len(tmp), -1, 24).sum(2))
                ci = bootstrap(by_year, 28)[1:]
                for (arm, other), interval in zip(PAIRS, ci, strict=True):
                    series = events[(events.版本 == arm) & (events.对照 == other)]

                    def avg(k):
                        return np.average(series[k], weights=series.小时)

                    delta = avg("每小时差")
                    matches(delta, interval[0])

                    def sensitivity(y, o):
                        frame = all_paths[y, o, tier, strategy]
                        return (frame[arm] - frame[other]).mean()

                    alt = sensitivity(2026, 1)
                    early = sensitivity(2022, 0)
                    positive = int((series.每小时差 > 1.0e-8).sum())
                    candidates = selected[selected.版本 == arm]
                    original = selected[selected.版本 == other]
                    worst = candidates.最大回撤.max() - original.最大回撤.max()
                    stress = candidates.最差日.min() - original.最差日.min()
                    changes.append(
                        [
                            tier,
                            strategy,
                            arm,
                            other,
                            delta,
                            positive,
                            worst,
                            stress,
                            alt,
                            early,
                            *interval[1:],
                            avg("减亏"),
                            avg("少赚"),
                            *[avg(k) for k in ATTR],
                        ]
                    )
                    if arm == 1 and other in (0, 2, 3):
                        enough = delta > 1.0e-8 and (
                            other != 0
                            or (alt > 1.0e-8 and positive >= 3 and worst <= 1.0e-7 and stress >= -1.0e-7)
                        )
                        gate.append([tier, strategy, arm, other, int(enough)])
    checks = []
    for model in MODELS:
        flags = [r[-1] for r in gate if r[1] == model]
        if len(flags) == 6 and all(flags) and not missing:
            checks.append(model)
    results = {
        "annual": (annual, account),
        "pairs": (pair, yearly),
        "timing": (r, signals),
        "monthly": (month, months),
        "summary": (
            "费用 策略 版本 说明 每小时 最大回撤 最差日 最差小时 波动 平均持仓 平均净持仓绝对值 每小时成本 每小时资金费 事后等持仓额增量 改善路径 路径 盈利月 最弱年度 最弱路径 绝对损益超10时数",
            rows,
        ),
        "contrasts": (
            "费用 策略 版本 对照 每小时差 改善年 最差回撤差 最差日差 递补增量 2022年增量 分段下界 分段上界 多重比较下界 减亏 少赚 "
            + " ".join(ATTR),
            changes,
        ),
        "risk-period": ("费用 策略 版本 说明 档位 状态 总时长 每小时增量 增量 原每小时 方案每小时", by_risk),
        "screen": ("费用 策略 版本 对照 符合", gate),
        "failure": ("年 递补 费用 策略 起点 延迟 版本 说明 原因", missing),
    }
    outputs = dict(save(n, *v) for n, v in results.items())
    frozen(
        HOME / "report.json",
        dict(
            program=digest(Path(__file__)),
            study=KEY,
            inputs=proofs,
            files=outputs,
            qualified=checks,
            invalid=len(missing),
            accounts=len(account),
            method="区域按事前预计波动分组。事后按全年平均名义持仓比例线性调整的基准仅用于归因。对时间序列按各年度连续28日为一组联合重采样，启动和延迟在每个小时等权。",
        ),
    )
    print(len(account), len(missing), checks)
    print([r[:10] for r in rows if r[2] in (0, 1)])
    print([r[:11] for r in changes if r[2] == 1 and r[3] == 0])


if __name__ == "__main__":
    main()
