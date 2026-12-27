from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.live_table import write
from sim.regime_observation import digest
from family_report import ROOT, CASES, matches
from rebalance_report import bootstrap

KEY = "9659a17762232eba90af2808d39dc194a8552b45a4bcc13b919ea1d49fbb90fa"
SPEC = ROOT / "allocation-timing.json"
SETTINGS = read(SPEC)["design"]
SOURCE = ROOT.parents[1]
DIR = ROOT / "allocation-timing"
PRIOR = ROOT / "review-allocation"
AXES = ["启动", "延迟"]
BOTH = ("regular", "pressure")
PAIRS = ((1, 0), (1, 2), (1, 3), (6, 7), (1, 4), (1, 5), (3, 0), (2, 0), (5, 0), (4, 0))
METRICS = "方向贡献 选币贡献 仓位贡献 成本影响 资金费影响 退出准备影响".split()
HOUR = 3600


def validate_signals(inputs, baseline, alternate, other):
    assert np.array_equal(inputs.时间, baseline.时间)
    matches(inputs.复盘, baseline.整体复盘)
    matches(inputs.时长, np.minimum(6.0, (baseline.当月终点 - baseline.时间) / HOUR))
    t = inputs.时间.to_numpy()
    assert np.all(np.diff(t) >= 6 * HOUR)
    times = dict(zip(t, inputs.复盘, strict=True))
    matches([times.get(v - 168 * HOUR, 1.0 / 3.0) for v in t], inputs.一周前)
    matches([int(v - 168 * HOUR in times) for v in t], inputs.一周前可用)
    ix = np.searchsorted(t, t - 720 * HOUR)
    earlier = np.arange(len(ix)) - ix
    history = np.r_[0.0, inputs.复盘.to_numpy().cumsum()]
    matches(
        np.where(earlier > 0, (history[:-1] - history[ix]) / np.maximum(earlier, 1), 1.0 / 3.0),
        inputs.先前均值,
    )
    matches(earlier, inputs.历史次数)
    mean = np.average(inputs.复盘, weights=inputs.时长)
    matches(np.full(len(t), mean), inputs.年均)
    if not alternate:
        assert inputs.另一池.isna().all()
    else:
        seen = dict(zip(other.时间, other.整体复盘, strict=True))
        matches([seen.get(v, 1.0 / 3.0) for v in t], inputs.另一池)
        matches([int(v in seen) for v in t], inputs.另一池可用)


def group(y, o, tier, receipts):
    key = f"{tier}-{y}-{o}"
    directory = DIR / key
    file = directory / "receipt.json"
    receipts[key] = digest(file)
    spec = read(file)
    assert spec["terms"] == KEY == digest(SPEC)
    assert spec["program"] == digest(SOURCE / "timing_portfolio.py") and spec["logic"] == digest(
        SOURCE / "equal_exposure.py"
    )
    assert all(digest(directory / k) == v for k, v in spec["tables"].items())
    previous = PRIOR / key
    assert digest(previous / "verified.json") == spec["origin"]

    def load_table(f):
        return pd.read_csv(f, float_precision="round_trip")

    def get(name):
        return load_table(directory / (name + ".csv"))

    data = get("scores")
    inputs = get("inputs")
    controls = get("baseline")
    adjustment = get("scales")
    matched = get("aligned")
    failed = get("missing")
    n = 18 if tier == "regular" else 12
    assert (
        len(data) == spec["count"]
        and len(failed) == spec["failed"]
        and len(data) + len(failed) == n * (9 if y == 2026 else 8)
    )
    assert len(controls) == n * 2 and controls.逐时差.max() < 1.0e-6 and controls.成本差.abs().max() < 1.0e-6
    assert not inputs.duplicated(AXES + ["时间"]).any() and not data.duplicated(AXES + ["版本"]).any()
    assert not matched.duplicated(AXES).any() and not adjustment.duplicated(AXES + ["批次"]).any()
    earlier = load_table(previous / "learning.csv")
    other = None
    if y == 2026:
        folder = PRIOR / f"{tier}-{y}-{1 - o}"
        assert spec["other"] == digest(folder / "verified.json")
        other = load_table(folder / "learning.csv")
    common = []
    for (phase, lag), observed in inputs.groupby(AXES):

        def sample(table):
            return table[(table.起点 == phase) & (table.延迟 == lag)].sort_values("时间")

        alt = sample(other) if y == 2026 else None
        original = sample(earlier)
        ordered = observed.sort_values("时间")
        validate_signals(ordered, original, y == 2026, alt)
        common.append(
            [
                y,
                o,
                tier,
                phase,
                lag,
                len(ordered),
                int(ordered.历史次数.eq(0).sum()),
                int(ordered.一周前可用.eq(0).sum()),
                int(ordered.另一池可用.eq(0).sum()) if y == 2026 else None,
                float(ordered.年均.iloc[0]),
            ]
        )
    assert len(common) == n
    with np.load(directory / "ledgers.npz", allow_pickle=False) as z:
        net = z["net"]
    assert np.isfinite(net).all() and len(net) == len(data) and (data.总小时 == net.shape[1]).all()
    matches(net.mean(1), data.每小时)
    matches(net.sum(1), data.净收益)
    matches(net.min(1), data.最差小时)
    matches(net.reshape(len(data), -1, 24).sum(2).min(1), data.最差日)
    matches(net.std(1, ddof=1), data.小时标准差)
    matches(data[METRICS].sum(1), data.每小时)
    nav = 10000.0 + np.column_stack([np.zeros(len(data)), net.cumsum(1)])
    matches(100.0 * (1.0 - nav / np.maximum.accumulate(nav, axis=1)).max(1), data.最大回撤)
    with np.load(previous / "hours.npz", allow_pickle=False) as z:
        prior = z["net"]
    old = load_table(previous / "profiles.csv")
    assert data.资金上限.between(0.0, 7500.0).all()
    for arm, x in [(0, 0), (1, 8)]:
        a = data[data.版本 == arm].sort_values(AXES)
        b = old[old.版本 == x].sort_values(["起点", "延迟"])
        assert np.array_equal(a[AXES].values, b[["起点", "延迟"]].values)
        matches(net[a.index], prior[b.index])
        matches(a.交易成本, b.交易成本)
        matches(a.成交数, b.成交数)
    if len(failed):
        return {}, [], [], [], common, failed.values.tolist()
    grouped = {idx: g.sort_values(AXES) for idx, g in data.groupby("版本")}
    adjusted = matched.sort_values(AXES)
    assert len(adjusted) == n
    q = {k: v.平均持仓.to_numpy() for k, v in grouped.items()}
    small = np.minimum(q[1], q[3])
    d = abs(q[6] - q[7]) / small
    matches(d, adjusted.偏差率)
    matches((d <= SETTINGS["match"]).astype(int), adjusted.达标)
    assert (abs(q[6] - q[7]) <= abs(q[1] - q[3]) + 1.0e-6).all()
    assert (adjusted.调整数 <= SETTINGS["limit"]).all()
    assert adjusted.调整数.sum() == len(adjustment)
    assert len(adjustment) == 0 or adjustment.预算.between(0.0, 7500.0).all()
    results = []
    states = {}
    comparisons = []
    for k, a in grouped.items():
        assert np.array_equal(a[AXES].values, adjusted[AXES].values)
        hours = net.shape[1]
        states[k] = net[a.index].mean(0)
        results.append(
            [
                y,
                o,
                tier,
                k,
                a.方法.iloc[0],
                hours,
                len(a),
                a.每小时.mean(),
                a.每小时.min(),
                a.最大回撤.max(),
                a.最差日.min(),
                a.最差小时.min(),
                a.平均持仓.mean(),
                a.平均净敞口绝对值.mean(),
                a.总成交额.mean() / hours,
                a.交易成本.mean() / hours,
                a.资金费净支出.mean() / hours,
                a.资金上限.mean(),
                a.小时标准差.mean(),
            ]
        )
    for arm, reference in PAIRS:
        a, b = grouped[arm], grouped[reference]
        delta = net[a.index] - net[b.index]
        gain = delta.mean()
        effects = a[METRICS].mean() - b[METRICS].mean()
        matches(effects.sum(), gain)
        comparisons.append(
            [
                y,
                o,
                tier,
                arm,
                reference,
                hours,
                gain,
                n,
                int((delta.sum(1) > 1.0e-6).sum()),
                a.最大回撤.max() - b.最大回撤.max(),
                a.最差日.min() - b.最差日.min(),
                a.平均持仓.mean() - b.平均持仓.mean(),
                a.平均净敞口绝对值.mean() - b.平均净敞口绝对值.mean(),
                *effects.values,
            ]
        )
    report = [
        [y, o, tier, phase, lag, u, v, m, n, dist, int(ok)]
        for (phase, lag), u, v, m, n, dist, ok in zip(
            adjusted[AXES].values, q[1], q[3], q[6], q[7], d, adjusted.达标, strict=True
        )
    ]
    return states, results, comparisons, report, common, []


def save(name, columns, items):
    def clean(x):
        if isinstance(x, (float, np.floating)):
            assert math.isfinite(x)
            return round(float(x), 9) or 0.0
        return x

    path = DIR / (name + ".csv")
    header = columns.split()
    assert all(len(row) == len(header) for row in items)
    write(path, header, [[clean(z) for z in row] for row in items])
    return path.name, digest(path)


def main():
    source = {}
    trials = {}
    annual = []
    matches_table = []
    gaps = []
    coverage = []
    failed = []
    for y, o in [*CASES, (2022, 0)]:
        for tier in BOTH:
            key = y, o, tier
            tracks, results, comparisons, report, common, errors = group(*key, source)
            trials[key] = tracks
            annual += results
            matches_table += comparisons
            gaps += report
            coverage += common
            failed += errors
    current = "年 递补 费用 版本 方法 小时 路径 每小时 最低路径 最差回撤 最差日 最差小时 平均持仓 平均净敞口绝对值 每小时成交额 每小时成本 每小时资金费 平均预算 小时波动"
    changes = (
        "年 递补 费用 版本 对照 小时 每小时差 路径 改善路径 最差回撤变化 最差日变化 平均持仓差 平均净敞口绝对值差 "
        + " ".join(METRICS)
    )
    compared = "年 递补 费用 启动 延迟 调整前复盘 调整前定比 复盘实际持仓 定比实际持仓 相对差 达标"
    history = "年 递补 费用 启动 延迟 有效次数 无历史 七天前缺失 跨池缺失 年平均份额"
    outputs = {
        "annual": (current, annual),
        "diff": (changes, matches_table),
        "matching": (compared, gaps),
        "sources": (history, coverage),
        "missing": ("年 递补 费用 启动 延迟 版本 原因", failed),
    }
    totals = []
    cross = []
    benefits = []
    gate = []
    components = []
    if not failed:
        table = pd.DataFrame(annual, columns=current.split())
        pairs = pd.DataFrame(matches_table, columns=changes.split())
        fit = pd.DataFrame(gaps, columns=compared.split())
        for tier in BOTH:

            def core(v):
                return v[(v.费用 == tier) & (v.递补 == 0) & (v.年 >= 2023)]

            each = core(table)
            differences = core(pairs)
            flags = core(fit)
            for k in range(8):
                entries = each[each.版本 == k]
                assert len(entries) == 4 and entries.小时.sum() == 34896

                def avg(col):
                    return np.average(entries[col], weights=entries.小时)

                totals.append(
                    [
                        tier,
                        k,
                        entries.方法.iloc[0],
                        avg("每小时"),
                        entries.最差回撤.max(),
                        entries.最差日.min(),
                        entries.最差小时.min(),
                        avg("平均持仓"),
                        avg("平均净敞口绝对值"),
                        avg("每小时成交额"),
                        avg("每小时成本"),
                        avg("每小时资金费"),
                        avg("平均预算"),
                        entries.最低路径.min(),
                        entries.每小时.min(),
                    ]
                )
            blocks = []
            for year in range(2023, 2027):
                ledger = trials[year, 0, tier]
                array = np.vstack([ledger[0] * 0] + [ledger[x] - ledger[y] for x, y in PAIRS])
                blocks.append(array.reshape(len(array), -1, 24).sum(2))
                base = ledger[0].mean()
                active = ledger[1].mean()
                fixed = ledger[3].mean()
                post = (ledger[6] - ledger[7]).mean()
                components.append(
                    [tier, year, active - base, fixed - base, active - fixed, post, active - fixed - post]
                )
            intervals = bootstrap(blocks, 28)[1:]
            for (x, y), detail in zip(PAIRS, intervals, strict=True):
                view = differences[(differences.版本 == x) & (differences.对照 == y)]

                def weighted(k):
                    return np.average(view[k], weights=view.小时)

                delta = weighted("每小时差")
                matches(delta, detail[0])
                left = each[each.版本 == x]
                right = each[each.版本 == y]
                dd = left.最差回撤.max() - right.最差回撤.max()
                day = left.最差日.min() - right.最差日.min()
                count = int((view.每小时差 > 1.0e-8).sum())
                alternative = trials[2026, 1, tier]
                alt = (alternative[x] - alternative[y]).mean()
                early = trials[2022, 0, tier]
                stress = (early[x] - early[y]).mean()
                benefits.append(
                    [
                        tier,
                        x,
                        y,
                        delta,
                        count,
                        alt,
                        stress,
                        dd,
                        day,
                        *detail[1:],
                        view.改善路径.sum(),
                        view.路径.sum(),
                        weighted("平均持仓差"),
                        weighted("平均净敞口绝对值差"),
                        *[weighted(s) for s in METRICS],
                    ]
                )
                if (x, y) in ((1, 3), (6, 7)):
                    ok = delta > 1e-8 and count >= 3 and alt > 1e-8 and dd <= 1.0 + 1e-7
                    gate.append([tier, x, y, int(ok and (x != 6 or flags.达标.min() == 1))])
            before = trials[2026, 0, tier]
            other = trials[2026, 1, tier]
            a, b = before[1] - before[0], before[8] - before[0]
            c, d = other[8] - other[0], other[1] - other[0]
            pool = ((c - a) + (d - b)) / 2.0
            choice = ((b - a) + (d - c)) / 2.0
            matches(pool + choice, d - a)
            shift = d - c - b + a
            month = pd.date_range("2026-01-01", periods=len(a), freq="h").month
            for selected in range(13):
                mask = np.ones(len(a), dtype=bool) if not selected else month == selected
                cross.append(
                    [
                        tier,
                        selected,
                        int(mask.sum()),
                        *[v[mask].mean() for v in (a, b, c, d, d - a, pool, choice, shift)],
                    ]
                )
    outputs["summary"] = (
        "费用 版本 方法 每小时 最差回撤 最差日 最差小时 平均持仓 平均净敞口绝对值 每小时成交额 每小时成本 每小时资金费 平均预算 最差路径 最差年",
        totals,
    )
    outputs["increments"] = (
        "费用 版本 对照 每小时增量 改善年 替补增量 压力年增量 回撤变化 最差日变化 分组下界 分组上界 多重比较下界 改善路径 路径数 持仓差 净敞口绝对值差 "
        + " ".join(METRICS),
        benefits,
    )
    outputs["pieces"] = (
        "费用 年 全程净增量 固定平均份额影响 相对定比剩余变化 匹配后变化 持仓匹配引起差异",
        components,
    )
    outputs["swap"] = (
        "费用 月 小时 原池原份额 原池替补份额 替补池原份额 替补池替补份额 总变化 合约池影响 份额变化影响 交互项",
        cross,
    )
    outputs["gates"] = ("费用 版本 对照 符合", gate)
    files = dict(save(n, *v) for n, v in outputs.items())
    accepted = len(gate) == 4 and all(v[-1] for v in gate) and not failed
    frozen(
        DIR / "result.json",
        dict(
            design=KEY,
            program=digest(Path(__file__)),
            receipts=source,
            files=files,
            passed=accepted,
            missing=len(failed),
            cases=len(annual),
            rationale="年度平均和实际持仓匹配是事后比较。2026合约池变化及重新分配影响取两种替换顺序的平均差，交互项不再加总。",
        ),
    )
    print(len(annual), len(failed), accepted, sum(x[-1] for x in gaps), len(gaps))
    print([r[:6] for r in totals if r[1] in (0, 1, 2, 3)])
    print([r[:11] for r in benefits if (r[1], r[2]) in ((1, 3), (6, 7))])
    print([r for r in cross if r[1] == 0])


if __name__ == "__main__":
    main()
