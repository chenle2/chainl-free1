from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.live_table import write
from family_report import ROOT, CASES, matches
from rebalance_report import bootstrap

CODE = ROOT.parents[1]
PLAN = ROOT / "late-signals.json"
DIR = ROOT / "late-signals"
KEY = "3be0deb991617d2fa542e59cd5285dff8ddc2a21515243906245228bd15df9d5"
REFERENCE = ROOT / "turn-activity"
STRATEGIES = read(PLAN)["design"]["roles"]
VARIANTS = read(PLAN)["design"]["actions"]
COLS = ["策略", "启动", "延迟"]
KEYS = COLS + ["版本"]
GROUPS = ("其他时段", "干预至下次调仓前", "紧接调仓时点")
LABELS = ("regular", "pressure")
PART = "方向 选币 分配 成本影响 资金费影响 退出准备影响".split()
TESTS = [(4, 0), (4, 1), (4, 2), (4, 3), (4, 5), (1, 0), (2, 0), (3, 0), (5, 0)]


def check_orders(schedule, receipts):
    assert schedule.原警告.eq(1).all()
    sign = np.sign(schedule.净敞口.to_numpy())
    assert (schedule.持仓合计 > 800.0).all() and (schedule.净敞口.abs() > 3500.0).all()
    trend = sign * schedule.六小时动量 < -0.85
    count = sign * (schedule.六小时上涨份额 - 0.5) < -0.15
    toward = sign * schedule.成交失衡 < -0.025
    assert (trend & (count | toward) & ~(count & toward & (schedule.波动比 > 1.6))).all()
    assert ((schedule.上次调仓 + schedule.小时槽 * 3600) == schedule.时点).all() and (
        schedule.小时槽 >= 1
    ).all()
    width = schedule.十五分钟前反向数 >= 11
    adverse = schedule.十五分钟前持仓变动 < -1.0e-7
    prior = (schedule.三十分钟前反向数 >= 11) & (schedule.三十分钟前持仓变动 < -1.0e-7)
    index = schedule.版本
    flag = (
        (index == 1)
        | ((index == 2) & width)
        | ((index == 3) & adverse)
        | ((index == 4) & width & adverse)
        | ((index == 5) & prior)
    )
    assert np.array_equal(flag.to_numpy().astype(int), schedule.允许.to_numpy())
    events = KEYS + ["时点"]
    assert not schedule.duplicated(events).any() and not receipts.duplicated(events).any()
    approved = schedule[flag]
    joined = receipts.merge(approved, on=events, how="outer", indicator=True)
    assert (joined["_merge"] == "both").all()
    active = joined[(joined.笔数 > 0) & (joined.风控覆盖 == 0)]
    assert not active.duplicated(KEYS + ["上次调仓"]).any()
    return active


def load(year, omit, tier, proof):
    name = f"{tier}-{year}-{omit}"
    folder = DIR / name
    record = folder / "registry.json"
    proof[name] = digest(record)
    run = read(record)
    assert run["plan"] == KEY == digest(PLAN)
    assert run["code"] == digest(CODE / "expiry_history.py") and run["logic"] == digest(
        CODE / "expiry_signal.py"
    )
    assert all(digest(folder / k) == v for k, v in run["files"].items())

    def get(file):
        return pd.read_csv(folder / (file + ".csv"), float_precision="round_trip")

    rows = get("profiles")
    signals = get("signals")
    receipts = get("orders")
    control = get("controls")
    periods = get("period")
    failed = get("exits")
    n = 18 if tier == "regular" else 12
    assert len(rows) + len(failed) == n * 12 and len(rows) == run["success"] and len(failed) == run["failure"]
    assert len(control) == n * 2 and control.差异.max() < 1.0e-6 and control.成本差.abs().max() < 1.0e-6
    assert len(periods) == len(rows) * 3 and not periods.duplicated(KEYS + ["时段"]).any()
    assert not rows.duplicated(KEYS).any() and set(rows.策略) == set(STRATEGIES)
    active = check_orders(signals, receipts)
    assert rows.允许次数.sum() == len(receipts) and rows.实际发生次.sum() == len(active)
    assert rows.警告次数.sum() == len(signals)
    matches(rows[PART].sum(1), rows.每小时)
    matches(periods[PART].sum(1), periods.净增量)
    with np.load(folder / "pnl.npz", allow_pickle=False) as data:
        net = data["pnl"]
    assert len(rows) == len(net) and (rows.小时 == net.shape[1]).all() and np.isfinite(net).all()
    matches(net.sum(1), rows.净收益)
    matches(net.mean(1), rows.每小时)
    matches(net.min(1), rows.最差小时)
    matches(net.reshape(len(net), -1, 24).sum(2).min(1), rows.最差日)
    path = 10000.0 + np.column_stack([np.zeros(len(net)), net.cumsum(1)])
    matches(100.0 * (1.0 - path / np.maximum.accumulate(path, axis=1)).max(1), rows.最大回撤)
    source = REFERENCE / name
    assert all(digest(source / file) == v for file, v in read(source / "verified.json")["files"].items())
    earlier = pd.read_csv(source / "accounts.csv")
    with np.load(source / "net.npz", allow_pickle=False) as bag:
        historic = bag["pnl"]
    old = (
        earlier[(earlier.版本 == 0) & earlier.策略.isin(STRATEGIES)]
        .rename(columns={"起点": "启动"})
        .sort_values(COLS)
    )
    baseline = rows[rows.版本 == 0].sort_values(COLS)
    assert np.array_equal(old[COLS].values, baseline[COLS].values)
    matches(net[baseline.index], historic[old.index])
    matches(baseline.成本, old.交易成本)
    matches(baseline.成交数, old.成交数)
    return rows, net, periods, active, signals, failed


def summarize(y, o, tier, proof):
    scores, net, time, active, signals, lost = load(y, o, tier, proof)
    if len(lost):
        return {}, [], [], [], [], lost.values.tolist()
    data = {}
    totals = []
    pairs = []
    intervals = []
    reasons = []
    for uid in STRATEGIES:
        focus = scores[scores.策略 == uid]
        old = focus[focus.版本 == 0].sort_values(COLS)
        for number, caption in enumerate(VARIANTS):
            group = focus[focus.版本 == number].sort_values(COLS)
            assert np.array_equal(group[COLS].values, old[COLS].values)
            series = net[group.index]
            diff = series - net[old.index]
            data[uid, number] = series.mean(0)
            n = series.shape[1]
            phases = time[(time.策略 == uid) & (time.版本 == number)]
            state = phases.groupby(COLS, sort=True).sum(numeric_only=True)
            matches(state.小时, n)
            matches(state.净增量, diff.sum(1))
            matches(state[PART].values / n, group[PART].values - old[PART].values)
            cells = active[(active.策略 == uid) & (active.版本 == number)]
            assert len(cells) == group.实际发生次.sum()
            starts = signals[(signals.策略 == uid) & (signals.版本 == number)]
            assert len(starts) == group.警告次数.sum()
            matches(group.实际调整额.sum(), cells.减多额.sum() + cells.减空额.sum())
            head = [y, o, tier, uid, number, caption]
            totals.append(
                [
                    *head,
                    len(group),
                    n,
                    series.mean(),
                    group.每小时.min(),
                    group.最大回撤.max(),
                    group.最差日.min(),
                    group.最差小时.min(),
                    group.平均敞口.mean(),
                    group.成本.mean() / n,
                    group.资金费.mean() / n,
                    group.总换手.mean() / n,
                    group.成交数.mean(),
                    len(starts),
                    starts.时点.nunique(),
                    len(cells),
                    cells.时点.nunique(),
                    group.实际发生次.mean(),
                    group.未成交.sum(),
                    group.部分成交.sum(),
                    group.资料缺失数.mean(),
                ]
            )
            for segment, title in enumerate(GROUPS):
                chosen = phases[phases.时段 == segment]
                assert len(chosen) == len(group)
                intervals.append(
                    [
                        *head,
                        segment,
                        title,
                        chosen.小时.mean(),
                        *chosen[PART].mean().values,
                        chosen.净增量.mean(),
                    ]
                )
            complete = starts[starts.十五分钟前反向数.notna()]
            wide = complete.十五分钟前反向数 >= 11
            worse = complete.十五分钟前持仓变动 < -1.0e-7
            reasons.append(
                [
                    *head,
                    len(starts),
                    len(complete),
                    int((wide & worse).sum()),
                    int((~wide & worse).sum()),
                    int((wide & ~worse).sum()),
                    int((~wide & ~worse).sum()),
                ]
            )
        for x, z in TESTS:
            left = focus[focus.版本 == x].sort_values(COLS)
            right = focus[focus.版本 == z].sort_values(COLS)
            a = net[left.index]
            b = net[right.index]
            gain = a - b
            source = left[PART].mean() - right[PART].mean()
            loss = (np.minimum(a, 0.0) - np.minimum(b, 0.0)).mean()
            miss = (np.maximum(b, 0.0) - np.maximum(a, 0.0)).mean()
            matches(loss - miss, gain.mean())
            matches(source.sum(), gain.mean())
            pairs.append(
                [
                    y,
                    o,
                    tier,
                    uid,
                    x,
                    z,
                    gain.shape[1],
                    gain.mean(),
                    int((gain.sum(1) > 1.0e-7).sum()),
                    len(gain),
                    left.最大回撤.max() - right.最大回撤.max(),
                    left.最差日.min() - right.最差日.min(),
                    loss,
                    miss,
                    *source.to_list(),
                ]
            )
    return data, totals, pairs, intervals, reasons, []


def write_rows(name, header, rows):
    def clean(x):
        if isinstance(x, (float, np.floating)):
            assert np.isfinite(x)
            return round(float(x), 9) or 0.0
        return x

    path = DIR / (name + ".csv")
    labels = header.split()
    assert all(len(r) == len(labels) for r in rows)
    write(path, labels, [[clean(x) for x in row] for row in rows])
    return path.name, digest(path)


def main():
    annual = []
    timing = []
    signals = []
    comparisons = []
    failures = []
    curves = {}
    proof = {}
    for y, o in CASES:
        for tier in LABELS:
            key = y, o, tier
            data, a, p, period, decisions, gaps = summarize(y, o, tier, proof)
            annual += a
            comparisons += p
            timing += period
            signals += decisions
            failures += gaps
            curves[key] = data
    base = "年 递补 情景 策略 版本 方案 "
    account = (
        base
        + "路径 小时 每小时 最差路径 最大回撤 最差日 最差小时 平均持仓 每小时成本 每小时资金费 每小时成交额 平均成交数 触发数 触发整点数 实际调整数 实际调整整点数 平均实际次数 未成交 部分成交 平均缺口"
    )
    pair = (
        "年 递补 情景 策略 版本 对照 小时 每小时增量 改善路径 路径 回撤差 最差日差 每小时减亏 每小时少赚 "
        + " ".join(PART)
    )
    phases = base + "时段编号 时段 小时 " + " ".join(PART) + " 净增量"
    summary = []
    estimates = []
    combined = []
    gates = []
    if not failures:
        profiles = pd.DataFrame(annual, columns=account.split())
        effects = pd.DataFrame(comparisons, columns=pair.split())
        stages = pd.DataFrame(timing, columns=phases.split())
        for tier in LABELS:
            for uid in STRATEGIES:

                def core(values):
                    return values[(values.情景 == tier) & (values.策略 == uid) & (values.递补 == 0)]

                original = core(profiles)
                matched = core(effects)
                grouped = core(stages)
                for arm, title in enumerate(VARIANTS):
                    sample = original[original.版本 == arm]
                    assert len(sample) == 4 and sample.小时.sum() == 34896

                    def weighted(k):
                        return np.average(sample[k], weights=sample.小时)

                    value = weighted("每小时")
                    summary.append(
                        [
                            tier,
                            uid,
                            arm,
                            title,
                            value,
                            sample.最大回撤.max(),
                            sample.最差日.min(),
                            sample.最差小时.min(),
                            weighted("平均持仓"),
                            weighted("每小时成本"),
                            weighted("每小时成交额"),
                            sample.触发数.sum(),
                            sample.触发整点数.sum(),
                            sample.实际调整数.sum(),
                            sample.实际调整整点数.sum(),
                            sample.平均实际次数.sum(),
                            sample.每小时.min(),
                            sample.最差路径.min(),
                        ]
                    )
                    segment = grouped[grouped.版本 == arm]
                    scope = original[original.版本 == 0]
                    matches(
                        segment.净增量.sum(), (value - np.average(scope.每小时, weights=scope.小时)) * 34896.0
                    )
                    for idx, phase in enumerate(GROUPS):
                        g = segment[segment.时段编号 == idx]
                        combined.append(
                            [
                                tier,
                                uid,
                                arm,
                                title,
                                idx,
                                phase,
                                g.小时.sum(),
                                *g[PART].sum().values,
                                g.净增量.sum(),
                            ]
                        )
                groupings = []
                for year in range(2023, 2027):
                    path = curves[year, 0, tier]
                    z = np.vstack([path[uid, 0] * 0.0] + [path[uid, v] - path[uid, k] for v, k in TESTS])
                    groupings.append(z.reshape(len(z), -1, 24).sum(2))
                for (v, k), bounds in zip(TESTS, bootstrap(groupings, 28)[1:], strict=True):
                    rows = matched[(matched.版本 == v) & (matched.对照 == k)]
                    left = original[original.版本 == v]
                    right = original[original.版本 == k]

                    def avg(col):
                        return np.average(rows[col], weights=rows.小时)

                    delta = avg("每小时增量")
                    matches(delta, bounds[0])
                    positive = int((rows.每小时增量 > 1.0e-8).sum())
                    w = curves[2026, 1, tier]
                    plus = (w[uid, v] - w[uid, k]).mean()
                    dd = left.最大回撤.max() - right.最大回撤.max()
                    worst = left.最差日.min() - right.最差日.min()
                    estimates.append(
                        [
                            tier,
                            uid,
                            v,
                            k,
                            delta,
                            positive,
                            plus,
                            dd,
                            worst,
                            *bounds[1:],
                            rows.改善路径.sum(),
                            rows.路径.sum(),
                            avg("每小时减亏"),
                            avg("每小时少赚"),
                            *[avg(f) for f in PART],
                        ]
                    )
                    if v == 4 and k in (0, 1):
                        passed = delta > 1.0e-8 and (
                            k == 1
                            or (positive >= 3 and plus > 1.0e-8 and dd <= 1.0 + 1.0e-8 and worst >= -1.0e-7)
                        )
                        gates.append([tier, uid, v, k, int(passed)])
    files = dict(
        [
            write_rows(name, cols, values)
            for name, cols, values in (
                ("annual", account, annual),
                ("pair", pair, comparisons),
                ("windows", phases, timing),
                (
                    "signals",
                    base + "警告次数 近价完整 两条件同时支持 只有持仓支持 只有涨跌分布支持 均未支持",
                    signals,
                ),
                ("lost", "年 递补 情景 策略 启动 延迟 版本 说明 原因", failures),
                (
                    "summary",
                    "情景 策略 版本 方案 每小时 最大回撤 最差日 最差小时 平均持仓 每小时成本 每小时成交额 警告数 警告整点数 干预数 干预整点数 路径平均干预数 最弱年 最弱路径",
                    summary,
                ),
                (
                    "contrasts",
                    "情景 策略 版本 对照 每小时增量 改善年 递补增量 最大回撤差 最差日差 分组下界 分组上界 多重比较下界 改善路径 路径 每小时减亏 每小时少赚 "
                    + " ".join(PART),
                    estimates,
                ),
                ("periods", "情景 策略 版本 方案 时段编号 时段 小时 " + " ".join(PART) + " 净增量", combined),
                ("decision", "情景 策略 版本 对照 通过", gates),
            )
        ]
    )
    chosen = [
        uid
        for uid in STRATEGIES
        if not failures and len(gates) == 8 and all(r[-1] for r in gates if r[1] == uid)
    ]
    frozen(
        DIR / "review.json",
        dict(
            plan=KEY,
            script=digest(Path(__file__)),
            folders=proof,
            tables=files,
            qualified=chosen,
            bad=len(failures),
            notes="历史分钟线用于复查方向。实际成交受延迟、数量和已记录主动买卖方向成交量约束。收益变化分解使用同一账户和相同年度窗口。",
        ),
    )
    print(len(annual), len(failures), chosen)
    print([row[:7] for row in summary if row[2] in (0, 1, 4)])
    print([row[:10] for row in estimates if row[2] == 4 and row[3] in (0, 1)])


if __name__ == "__main__":
    main()
