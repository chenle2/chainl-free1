from __future__ import annotations
from pathlib import Path
from collections import deque
import math
import numpy as np
import pandas as pd
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.live_table import write
from family_report import ROOT, CASES, matches
from rebalance_report import bootstrap

CODE = ROOT.parents[1]
HOME = ROOT / "review-horizons"
BEFORE = ROOT / "breadth-memory"
PRIOR = HOME.with_suffix(".json")
KEY = "78d8ab0a1996107334a03dadaaa7c20b90caefed47d105ec5e01763fbeee25f5"
PROGRAM = CODE / "review_continuation.py"
CLOCK = 3600
MEASURE = (5, 6, 11, 17)
AXES = ["启动", "延迟"]
PAIR = AXES + ["版本"]
STUDY = (*CASES, (2022, 0))
PROFILES = ["regular", "pressure"]
DUELS = [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (3, 1), (3, 5), (2, 1), (4, 1)]
METRICS = ["价格影响", "交易成本影响", "资金费影响", "估值准备影响", "净增量"]


def expected(now, tapes, h):
    last = now - CLOCK
    chosen = deque()
    for when, row in reversed(tapes.items()):
        end = when + h * CLOCK
        if end > last or not row.可比:
            continue
        chosen.appendleft((when, row.定向减仓增量, row.相对分散增量))
        last = when
        if len(chosen) == 12:
            break
    if not chosen:
        return 0, None, 0
    m = np.array(chosen)[:, 1:]
    valid = int(len(m) >= 4 and np.min(m.mean(0)) > 1.0e-7 and np.min(np.median(m, axis=0)) > 1.0e-7)
    return len(chosen), chosen[-1][0] + h * CLOCK, valid


def verify_timing(original, events, changes):
    assert not events.duplicated(AXES + ["时间", "观测小时"]).any()
    matches(
        events.定向减仓增量,
        events[["定向减仓价格影响", "定向减仓费用影响", "定向减仓资金费影响", "定向减仓估值准备影响"]].sum(1),
    )
    assert (events.经验最近结束.isna() | (events.经验最近结束 <= events.时间 - CLOCK)).all()
    assert (events.既往数 <= 12).all()
    assert not changes.duplicated(PAIR + ["时间"]).any()
    results = []
    for (phase, lag), old in original.groupby(AXES):
        context = events[(events.启动 == phase) & (events.延迟 == lag)]
        executed = changes[(changes.启动 == phase) & (changes.延迟 == lag)]
        lookup = {
            h: {int(row.时间): row for row in context[context.观测小时 == h].sort_values("时间").itertuples()}
            for h in MEASURE
        }
        assert set(lookup[5]) == set(old.时间)
        for h0, h in zip(MEASURE, MEASURE[1:]):
            assert set(lookup[h]) <= set(lookup[h0])
        signals = {v: set() for v in range(6)}
        for base in old.itertuples():
            now = int(base.时间)
            start = lookup[5][now]
            assert abs(start.定向减仓增量 - base.净差) < 1.0e-6 and start.通过 == base.通过
            assert abs(start.相对分散增量 - base.相对分散) < 1.0e-6 and start.可比 == base.可比
            flags = []
            for arm, h in enumerate(MEASURE, 1):
                count, last, ok = expected(now, lookup[h], h)
                if ok:
                    signals[arm].add(now)
                flags.append(ok)
                if now not in lookup[h]:
                    continue
                observed = lookup[h][now]
                assert observed.既往数 == count and observed.通过 == ok and observed.可比 == base.可比
                if last is not None:
                    assert observed.经验最近结束 == last
                if h == 6:
                    assert (
                        abs(observed.定向减仓增量 - start.定向减仓增量 - observed.后续首次调仓差额) < 1.0e-6
                    )
            data = [lookup[h][now].定向减仓增量 if now in lookup[h] else None for h in MEASURE]
            results.append([base.年, base.递补, base.费用, phase, lag, now, *flags, *data])
        signals[5] = signals[3]
        for variant in range(6):
            assert set(executed[executed.版本 == variant].时间) == signals[variant]
    return results


def validate(y, o, tier, proofs):
    name = f"{tier}-{y}-{o}"
    source = HOME / name
    old = BEFORE / name
    receipt = source / "index.json"
    proofs[name] = digest(receipt)
    record = read(receipt)
    assert record["code"] == digest(PROGRAM) and record["plan"] == KEY == digest(PRIOR)
    assert record["prior"] == digest(CODE / "review_duration.py")
    assert record["control"] == digest(old / "receipt.json") and all(
        digest(source / k) == v for k, v in record["files"].items()
    )
    assert all(digest(old / k) == v for k, v in read(old / "receipt.json")["files"].items())

    def dataset(stem):
        return pd.read_csv(source / (stem + ".csv"))

    accounts = dataset("accounts")
    missing = dataset("rejected")
    phases = dataset("phases")
    cases = dataset("episodes")
    actions = dataset("changes")
    controls = dataset("proof")
    n = 18 if tier == "regular" else 12
    assert (
        len(accounts) == record["valid"]
        and len(missing) == record["failures"]
        and len(accounts) + len(missing) == n * 6
    )
    assert not accounts.duplicated(PAIR).any() and not phases.duplicated(PAIR + ["阶段编号"]).any()
    assert (
        len(controls) == n * 2
        and controls.成本差.abs().max() < 1.0e-6
        and controls.净收益误差.abs().max() < 1.0e-6
    )
    assert len(phases) == len(accounts) * 4 and (phases.总小时 >= 0).all()
    assert phases[phases.阶段编号 == 3].净增量.abs().max() < 1.0e-6
    matches(phases[METRICS[:-1]].sum(1), phases.净增量)
    with np.load(source / "hours.npz", allow_pickle=False) as bag:
        net = bag["net"]
    assert np.isfinite(net).all() and net.shape[0] == len(accounts) and (accounts.小时 == net.shape[1]).all()
    matches(net.sum(1), accounts.净收益)
    matches(net.mean(1), accounts.每小时净收益)
    matches(net.min(1), accounts.最差小时)
    matches(net.reshape(len(net), -1, 24).sum(2).min(1), accounts.最差日)
    wealth = 10000.0 + np.column_stack([np.zeros(len(net)), net.cumsum(1)])
    matches(100 * (1 - wealth / np.maximum.accumulate(wealth, axis=1)).max(1), accounts.最大回撤)
    previous = pd.read_csv(old / "results.csv")
    previous_events = pd.read_csv(old / "events.csv")
    with np.load(old / "hours.npz", allow_pickle=False) as z:
        baseline = z["net"]
    for arm, prior in ((0, 0), (1, 5)):
        a = accounts[accounts.版本 == arm].sort_values(AXES)
        b = previous[previous.版本 == prior].sort_values(AXES)
        assert np.array_equal(a[AXES].values, b[AXES].values)
        matches(net[a.index], baseline[b.index])
        matches(a.总成本, b.交易总成本)
        matches(a.成交数, b.成交数)
    if len(missing):
        return None, None, missing.values.tolist(), [], [], []
    effects = verify_timing(previous_events, cases, actions)
    results = []
    groups = []
    series = {}
    for arm, description in enumerate(read(PRIOR)["design"]["variants"]):
        rows = accounts[accounts.版本 == arm].sort_values(AXES)
        base = accounts[accounts.版本 == 0].sort_values(AXES)
        assert len(rows) == n and np.array_equal(rows[AXES].values, base[AXES].values)
        series[arm] = net[rows.index].mean(0)
        gain = net[rows.index] - net[base.index]
        trades = actions[actions.版本 == arm]
        actual = trades[(trades.方向符合 == 1) & (trades.风控覆盖 == 0) & (trades.实际额 > 1.0e-8)]
        assert rows.实际减仓次数.sum() == len(actual)
        selected = phases[phases.版本 == arm]
        tab = selected.groupby(AXES, sort=True)[METRICS + ["总小时"]].sum().reset_index()
        assert np.array_equal(tab[AXES].values, rows[AXES].values)
        matches(tab.净增量, gain.sum(1))
        matches(tab.总小时, rows.小时)
        matches(tab.交易成本影响, base.总成本.to_numpy() - rows.总成本.to_numpy())
        matches(tab.资金费影响, base.资金费.to_numpy() - rows.资金费.to_numpy())
        matches(tab.估值准备影响, 0.0)
        tag = [y, o, tier, arm, description]
        results.append(
            [
                *tag,
                len(rows),
                net.shape[1],
                series[arm].mean(),
                rows.每小时净收益.min(),
                rows.每小时净收益.max(),
                rows.最大回撤.max(),
                rows.最差日.min(),
                rows.最差小时.min(),
                rows.总成本.mean() / net.shape[1],
                rows.资金费.mean() / net.shape[1],
                rows.计划次数.mean(),
                rows.实际减仓次数.mean(),
                rows.减仓额.mean(),
                len(actual),
                actual.时间.nunique(),
                int((gain.sum(1) > 1.0e-7).sum()),
                int((gain.sum(1) < -1.0e-7).sum()),
            ]
        )
        for (stamp, scope), block in selected.groupby(["阶段编号", "时段"]):
            assert len(block) == n
            groups.append([*tag, stamp, scope, block.总小时.mean(), *block[METRICS].mean().tolist()])
    return results, series, [], groups, effects, cases


def publish(name, header, items):
    def clean(v):
        if isinstance(v, (float, np.floating)):
            assert math.isfinite(v)
            return round(float(v), 9) or 0.0
        return v

    path = HOME / (name + ".csv")
    labels = header.split()
    assert all(len(row) == len(labels) for row in items)
    write(path, labels, [[clean(v) for v in row] for row in items])
    return path.name, digest(path)


def validate_all():
    proofs = {}
    rows = []
    outcomes = {}
    conflicts = []
    phases = []
    moments = []
    legacy = []
    for y, o in STUDY:
        for tier in PROFILES:
            table, series, missing, sources, gate, tickets = validate(y, o, tier, proofs)
            if missing:
                conflicts += missing
                continue
            rows += table
            outcomes[y, o, tier] = series
            phases += sources
            moments += gate
            legacy.append(tickets)
    files = {}
    annual = "年 递补 费用 版本 方案 路径 小时 每小时 最差路径 最佳路径 回撤 最差日 最差小时 单位成本 单位资金费 建议数 干预数 减仓额 干预合计 干预整点数 改善路径 恶化路径"
    phase = (
        "年 递补 费用 版本 方案 阶段编号 时段 小时 价格贡献 交易成本贡献 资金费贡献 估值准备贡献 净收益增量"
    )
    decisions = "年 递补 费用 启动 延迟 时间 五小时同意 六小时同意 十一小时同意 十七小时同意 五小时增量 六小时增量 十一小时增量 十七小时增量"
    files["annual"] = (annual, rows)
    files["attribution"] = (phase, phases)
    files["decisions"] = (decisions, moments)
    files["missing"] = ("年 递补 费用 启动 延迟 版本 原因", conflicts)
    combined = []
    changes = []
    matches_by_time = []
    split = []
    gates = []
    pair = []
    scene = []
    if not conflicts:
        a = pd.DataFrame(rows, columns=annual.split())
        p = pd.DataFrame(phases, columns=phase.split())
        d = pd.DataFrame(moments, columns=decisions.split())
        active = pd.concat(legacy, ignore_index=True)
        for tier in PROFILES:

            def take(data):
                return data[(data.费用 == tier) & (data.递补 == 0) & (data.年 >= 2023)]

            years = take(a)
            effects = take(p)
            actions = take(d)
            snapshots = take(active)
            samples = []
            for y in range(2023, 2027):
                ledger = outcomes[y, 0, tier]
                day = np.vstack([ledger[0] * 0] + [ledger[x] - ledger[z] for x, z in DUELS])
                samples.append(day.reshape(len(day), -1, 24).sum(2))
            statistics = bootstrap(samples, 28)[1:]
            for arm, description in enumerate(read(PRIOR)["design"]["variants"]):
                group = years[years.版本 == arm].sort_values("年")
                assert len(group) == 4

                def avg(field):
                    return np.average(group[field], weights=group.小时)

                delta = avg("每小时") - np.average(
                    years[years.版本 == 0].每小时, weights=years[years.版本 == 0].小时
                )
                net = effects[effects.版本 == arm]
                matches(net.净收益增量.sum(), delta * group.小时.sum())
                combined.append(
                    [
                        tier,
                        arm,
                        description,
                        group.小时.sum(),
                        avg("每小时"),
                        delta,
                        group.回撤.max(),
                        group.最差日.min(),
                        group.最差小时.min(),
                        avg("单位成本"),
                        avg("单位资金费"),
                        group.干预数.sum(),
                        group.干预整点数.sum(),
                        group.减仓额.sum(),
                        group.改善路径.sum(),
                        group.恶化路径.sum(),
                    ]
                )
                for (clock, label), sample in net.groupby(["阶段编号", "时段"]):
                    assert len(sample) == 4
                    split.append(
                        [
                            tier,
                            arm,
                            description,
                            clock,
                            label,
                            *sample[
                                [
                                    "小时",
                                    "价格贡献",
                                    "交易成本贡献",
                                    "资金费贡献",
                                    "估值准备贡献",
                                    "净收益增量",
                                ]
                            ]
                            .sum()
                            .tolist(),
                        ]
                    )
            for (x, z), stat in zip(DUELS, statistics, strict=True):
                left = years[years.版本 == x].sort_values("年")
                right = years[years.版本 == z].sort_values("年")
                profits = left.每小时.to_numpy() - right.每小时.to_numpy()
                diff = np.average(profits, weights=left.小时)
                matches(diff, stat[0])
                worst = (left.回撤.to_numpy() - right.回撤.to_numpy()).max()
                positive = (profits > 1.0e-8).sum()

                def excess(c):
                    return (c[x] - c[z]).mean()

                alt = excess(outcomes[2026, 1, tier])
                stress = excess(outcomes[2022, 0, tier])
                changes.append([tier, x, z, diff, int(positive), worst, alt, stress, *stat[1:]])
                if x == 3:
                    qualified = diff > 1.0e-8 and (z != 0 or (positive >= 3 and worst <= 1 and alt > 1.0e-8))
                    gates.append([tier, x, z, int(qualified)])
            for which in ["六小时同意", "十一小时同意", "十七小时同意"]:
                prev = actions.五小时同意
                after = actions[which]
                for past, new in [(0, 0), (0, 1), (1, 0), (1, 1)]:
                    subset = actions[(prev == past) & (after == new)]
                    n = subset.时间.nunique()
                    averages = (
                        subset.groupby("时间")[["五小时增量", "六小时增量", "十一小时增量", "十七小时增量"]]
                        .mean()
                        .dropna()
                    )
                    pair.append(
                        [
                            tier,
                            which,
                            past,
                            new,
                            len(subset),
                            n,
                            len(averages),
                            *(averages.mean().tolist() if len(averages) else [None] * 4),
                        ]
                    )
            for label, subset in [
                ("全部", actions),
                ("五小时同意", actions[actions.五小时同意 == 1]),
                ("十一小时同意", actions[actions.十一小时同意 == 1]),
            ]:
                for h in MEASURE:
                    outcome = snapshots[snapshots.观测小时 == h]
                    found = outcome.merge(subset[AXES + ["时间"]], on=AXES + ["时间"], validate="one_to_one")
                    if not len(found):
                        continue
                    means = found.groupby("时间").mean(numeric_only=True)
                    data = means.定向减仓增量
                    matches_by_time.append(
                        [
                            tier,
                            label,
                            h,
                            len(found),
                            len(data),
                            data.mean(),
                            data.median(),
                            means.相对分散增量.mean(),
                            (data > 1.0e-7).sum(),
                            (data < -1.0e-7).sum(),
                            means.定向减仓价格影响.mean(),
                            means.定向减仓费用影响.mean(),
                            means.定向减仓资金费影响.mean(),
                            means.定向减仓估值准备影响.mean(),
                            means.与维持名义额绝对差.mean(),
                            (means.持仓数量差异数 > 0).sum(),
                        ]
                    )
                aligned = (
                    subset.dropna()
                    .groupby("时间")[["五小时增量", "六小时增量", "十一小时增量", "十七小时增量"]]
                    .mean()
                )
                if len(aligned):
                    count = int((aligned.五小时增量 * aligned.十一小时增量 < 0).sum())
                    scene.append([tier, label, len(aligned), *aligned.mean().tolist(), count])
        assert len(gates) == 6
    files["summary"] = (
        "费用 版本 方案 总小时 每小时 每小时相对基准 回撤 最差日 最差小时 单位成本 单位资金费 四年平均干预数 干预整点数 平均总减仓额 改善路径 恶化路径",
        combined,
    )
    files["by-time"] = (
        "费用 版本 方案 阶段编号 时段 小时 价格影响 成本影响 资金费影响 平仓准备影响 净增量",
        split,
    )
    files["contrasts"] = (
        "费用 版本 对照 每小时增量 改善年 最差回撤变化 递补增量 早期压力年增量 分段下界 分段上界 多重比较下界",
        changes,
    )
    files["rule-comparison"] = (
        "费用 对比 初版允许 新版允许 路径事件数 不同整点数 完整记录整点数 五小时均值 六小时均值 十一小时均值 十七小时均值",
        pair,
    )
    files["outcomes"] = (
        "费用 条件 评价小时 路径事件数 不同整点数 定向均值 定向中位 相对分散均值 改善 恶化 价格影响 成本影响 资金费影响 平仓准备影响 持仓绝对差额 持仓不同数",
        matches_by_time,
    )
    files["aligned"] = (
        "费用 条件 完整记录整点数 五小时均值 六小时均值 十一小时均值 十七小时均值 五与十一异号",
        scene,
    )
    files["gates"] = ("费用 版本 对照 达标", gates)
    complete = not conflicts and len(gates) == 6 and all(r[-1] for r in gates)
    output = dict(publish(label, *v) for label, v in files.items())
    frozen(
        HOME / "verified.json",
        dict(
            screen=complete,
            sources=proofs,
            code=digest(Path(__file__)),
            control=KEY,
            files=output,
            quantity=len(rows),
            failed=len(conflicts),
            explanation="单次动作从当时原账户持仓分支，按同一整点等权。总体净增量按连续模拟账户的实际持仓与成本分别核算，每年本金重置，年度间按小时加权。",
        ),
    )
    print("汇总", len(rows), len(moments), len(conflicts), complete)
    print([tuple(row[:7]) for row in combined if row[1] in (1, 3)])
    print([tuple(r[:8]) for r in changes if r[1] == 3])


if __name__ == "__main__":
    validate_all()
