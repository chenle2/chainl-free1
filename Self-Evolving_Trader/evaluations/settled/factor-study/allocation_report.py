from __future__ import annotations
from pathlib import Path
from collections import deque
from bisect import bisect_left, insort
import math
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from family_report import ROOT, CASES, matches
from rebalance_report import bootstrap

KEY = "41fd28627888b70d5196e0c8a9140455918d862a468ccc2dd74f59dc50183a50"
CODE = ROOT.parents[1]
DIR = ROOT / "review-allocation"
CONTROL = ROOT / "net-positions-budget"
SPEC = ROOT / "review-allocation.json"
HOUR = 3600
LEGEND = read(SPEC)["design"]["rules"]
CAMPAIGNS = ("regular", "pressure")
AXES = ["起点", "延迟"]
PREF = AXES + ["版本"]
EFFECT = "方向贡献 选币贡献 仓位贡献 成本影响 资金费影响 退出准备影响".split()
FEES = "方向 选币 仓位 成本 资金费 退出准备".split()
PAIRS = (
    (7, 0),
    (7, 8),
    (7, 9),
    (7, 10),
    (7, 2),
    (7, 5),
    (7, 6),
    (7, 1),
    (7, 3),
    (7, 4),
    (5, 0),
    (6, 0),
    (8, 0),
    (9, 0),
    (10, 0),
)
BASE = 1.0 / 3.0
SCOPE = {
    -3: "当时未调仓",
    -2: "记录不足",
    -1: "优先留仓波动分位较高",
    0: "波动分位接近",
    1: "反弹减半波动分位较高",
}


class Scores:
    def __init__(self):
        self.trades = deque()
        self.values = []

    def add(self, t, v):
        self.trades.append((t, v))
        insort(self.values, v)

    def asof(self, t):
        while self.trades and self.trades[0][0] < t - 90 * 24 * HOUR:
            _, v = self.trades.popleft()
            i = bisect_left(self.values, v)
            assert self.values.pop(i) == v
        n = len(self.values)
        if n == 0:
            return 0, None, None, None, BASE
        avg = math.fsum(self.values) / n
        median = 0.5 * (self.values[(n - 1) // 2] + self.values[n // 2])
        latest = self.trades[-1][0] + 6 * HOUR
        assert latest <= t - HOUR
        share = BASE
        if n >= 8:
            if min(avg, median) > 1e-7:
                share = 0.5
            elif max(avg, median) < -1e-7:
                share = 1 / 6
        return n, avg, median, latest, share


def same_number(v, w):
    if v is None:
        assert pd.isna(w)
    else:
        assert abs(v - w) < 1e-6, (v, w)


def check_rank(items):
    queue = deque()
    for r in items.itertuples():
        t = int(r.时间)
        while queue and queue[0][0] < t - 720 * HOUR:
            queue.popleft()
        assert len(queue) == r.波动记录 and r.行情截止 == t - HOUR
        if r.有效 and len(queue) >= 32:
            ranks = []
            for k, x in enumerate((r.反弹波动, r.留仓波动), 1):
                ranks.append(
                    sum((1.0 if rec[k] < x else 0.5 if rec[k] == x else 0.0) for rec in queue) / len(queue)
                )
            matches(ranks, [r.反弹分位, r.留仓分位])
            expected = 1 if ranks[0] - ranks[1] >= 0.25 else -1 if ranks[1] - ranks[0] >= 0.25 else 0
            assert r.状态 == expected
        else:
            assert r.状态 == -2 and pd.isna(r.反弹分位) and pd.isna(r.留仓分位)
        if r.有效:
            queue.append((t, r.反弹波动, r.留仓波动))


def confirm_labels(sample, delta, origin):
    pools = {s: Scores() for s in (-2, -1, 0, 1)}
    full = Scores()
    future = deque()
    prior = {}
    earlier = deque()
    last = -1
    for r in sample.itertuples():
        t = int(r.时间)
        assert last < 0 or t >= last + 6 * HOUR
        last = t
        state = int(r.状态)
        while future and future[0][0] + 7 * HOUR <= t:
            when, condition, gain = future.popleft()
            pools[condition].add(when, gain)
            full.add(when, gain)
        n, avg, cent, deadline, requested = (
            pools[state].asof(t) if state != -2 else (0, None, None, None, BASE)
        )
        k, mu, mid, expiry, general = full.asof(t)
        assert r.同状态数 == n and r.总体数 == k
        for a, b in [
            (avg, r.同状态均值),
            (cent, r.同状态中位),
            (deadline, r.同状态最近到期),
            (mu, r.总体均值),
            (mid, r.总体中位),
            (expiry, r.总体最近到期),
        ]:
            same_number(a, b)
        while earlier and earlier[0][0] < t - 720 * HOUR:
            earlier.popleft()
        if state != -2:
            rolling = math.fsum(v for _, v in earlier) / len(earlier) if earlier else BASE
            delayed = prior.get(t - 168 * HOUR, BASE)
            high = (2 + state) / 6.0
            low = (2 - state) / 6.0
        else:
            high = low = general = delayed = rolling = BASE
        for v, w in zip(
            (high, low, requested, general, delayed, rolling),
            (r.偏高, r.偏低, r.条件复盘, r.整体复盘, r.一周前, r.平均比例),
            strict=True,
        ):
            same_number(v, w)
        prior[t] = requested
        earlier.append((t, requested))
        if t + 6 * HOUR <= r.当月终点:
            start = (t - origin) // HOUR
            assert 0 <= start and start + 6 <= len(delta)
            actual = math.fsum(delta[start : start + 6])
            assert abs(r.对照差 - actual) < 1.0e-6
            if r.有效:
                future.append((t, state, float(r.对照差)))
        else:
            assert pd.isna(r.对照差)


def load(y, o, tier, proof):
    name = f"{tier}-{y}-{o}"
    folder = DIR / name
    f = folder / "verified.json"
    journal = read(f)
    proof[name] = digest(f)
    assert journal["terms"] == KEY == digest(SPEC)
    assert journal["code"] == digest(CODE / "allocation_paths.py") and journal["inputs"] == digest(
        CODE / "conditional_allocation.py"
    )
    assert all(digest(folder / k) == v for k, v in journal["files"].items())
    old = CONTROL / name
    assert digest(old / "manifest.json") == journal["previous"]
    assert all(digest(old / k) == v for k, v in read(old / "manifest.json")["files"].items())

    def frame(f):
        return pd.read_csv(folder / (f + ".csv"), float_precision="round_trip")

    a = frame("profiles")
    m = frame("failed")
    groups = frame("parts")
    gate = frame("learning")
    audit = frame("controls")
    n = 18 if tier == "regular" else 12
    assert len(a) == journal["valid"] and len(m) == journal["failed"] and len(a) + len(m) == n * 11
    assert len(audit) == n * 4 and audit.最大误差.max() < 1.0e-6 and audit.成本差.abs().max() < 1.0e-6
    assert not a.duplicated(PREF).any() and not gate.duplicated(AXES + ["时间"]).any()
    assert len(groups) == len(a) * 5 and not groups.duplicated(PREF + ["状态"]).any()
    with np.load(folder / "hours.npz", allow_pickle=False) as data:
        net = data["net"]
    assert net.shape[0] == len(a) and (a.总小时 == net.shape[1]).all() and np.isfinite(net).all()
    matches(net.mean(1), a.每小时)
    matches(net.sum(1), a.净收益)
    matches(net.min(1), a.最差小时)
    matches(net.std(axis=1, ddof=1), a.小时波动)
    matches(net.reshape(len(a), -1, 24).sum(2).min(1), a.最差日)
    matches(a[EFFECT].sum(axis=1), a.每小时)
    nav = 10000 + np.column_stack([np.zeros(len(net)), net.cumsum(1)])
    matches(100.0 * (1.0 - nav / np.maximum.accumulate(nav, axis=1)).max(1), a.最大回撤)
    matches(groups[FEES].sum(1), groups.净收益)
    with np.load(old / "series.npz", allow_pickle=False) as d:
        prev = d["net"]
    past = pd.read_csv(old / "table.csv")
    for left, right in ((0, 0), (2, 1), (3, 2), (4, 3)):
        x = a[a.版本 == left].sort_values(AXES)
        b = past[past.版本 == right].sort_values(AXES)
        assert np.array_equal(x[AXES].values, b[AXES].values)
        matches(net[x.index], prev[b.index])
        matches(x.交易成本, b.交易成本)
        matches(x.成交数, b.成交数)
    zero = int(pd.Timestamp(f"{y}-01-01", tz="UTC").timestamp())
    idx = {(int(r.起点), int(r.延迟), int(r.版本)): i for i, r in a.iterrows()}
    for phase, items in gate.groupby("起点"):
        first = None
        for delay, records in items.groupby("延迟"):
            current = records.sort_values("时间")
            if first is None:
                check_rank(current)
                first = current
            else:
                cols = ["时间", "状态", "反弹波动", "留仓波动", "有效"]
                matches(first[cols].values, current[cols].values)
            delta = net[idx[phase, delay, 2]] - net[idx[phase, delay, 1]]
            confirm_labels(current, delta, zero)
    return a, net, m, gate, groups


def results(year, omit, tier, proof):
    profiles, net, problems, signals, parts = load(year, omit, tier, proof)
    if len(problems):
        return {}, [], [], [], [], [], problems.values.tolist()
    frames = {}
    summaries = []
    segments = []
    comparisons = []
    activity = []
    calendar = []
    months = pd.date_range(f"{year}-01-01", periods=net.shape[1], freq="h").month
    lead = [year, omit, tier]
    first = profiles[profiles.版本 == 0].sort_values(AXES)
    for k, label in enumerate(LEGEND):
        report = profiles[profiles.版本 == k].sort_values(AXES)
        assert np.array_equal(first[AXES].values, report[AXES].values)
        series = net[report.index]
        n = series.shape[1]
        frames[k] = series.mean(0)
        units = parts[parts.版本 == k]
        totals = units.groupby(AXES, sort=True)[["小时", "反弹份额合计", "净收益", *FEES]].sum()
        matches(totals.小时, n)
        matches(totals.净收益, report.净收益)
        matches(totals[FEES].values / n, report[EFFECT])
        active = units[units.状态 != -3].groupby(AXES, sort=True).小时.sum()
        matches(totals.反弹份额合计 / active, report.平均反弹份额)
        prefix = [*lead, k, label]
        summaries.append(
            [
                *prefix,
                n,
                len(report),
                series.mean(),
                report.每小时.min(),
                report.每小时.max(),
                report.最大回撤.max(),
                report.最差日.min(),
                report.最差小时.min(),
                report.小时波动.mean(),
                report.平均持仓.mean(),
                report.平均净敞口绝对值.mean(),
                report.平均反弹份额.mean(),
                report.交易成本.mean() / n,
                report.资金费净支出.mean() / n,
                report.成交数.mean(),
                report.部分.sum(),
                report.未成交.sum(),
                *report[EFFECT].mean().values,
            ]
        )
        for m in range(1, 13):
            data = series[:, months == m]
            assert data.shape[1] > 0
            calendar.append([*prefix, m, data.shape[1], data.mean(), int((data.sum(axis=1) > 1.0e-6).sum())])
        for code, state in units.groupby("状态"):
            assert len(state) == len(report)
            elapsed = state.小时.sum()
            segments.append(
                [
                    *prefix,
                    int(code),
                    SCOPE[int(code)],
                    elapsed / len(report),
                    state.反弹份额合计.sum() / len(report),
                    state.净收益.mean(),
                    *state[FEES].mean().values,
                ]
            )
    for x, z in PAIRS:
        fore = profiles[profiles.版本 == x].sort_values(AXES)
        other = profiles[profiles.版本 == z].sort_values(AXES)
        a = net[fore.index]
        b = net[other.index]
        delta = a - b
        daily = delta.reshape(len(delta), -1, 24).sum(2)
        movements = fore[EFFECT].mean() - other[EFFECT].mean()
        matches(delta.mean(), movements.sum())
        avoid = (np.minimum(a, 0) - np.minimum(b, 0)).mean()
        miss = (np.maximum(b, 0) - np.maximum(a, 0)).mean()
        matches(avoid - miss, delta.mean())
        positive = int((delta.sum(1) > 1e-7).sum())
        share = fore.平均反弹份额.mean() - other.平均反弹份额.mean()
        comparisons.append(
            [
                *lead,
                x,
                z,
                delta.shape[1],
                delta.mean(),
                positive,
                len(fore),
                fore.最大回撤.max() - other.最大回撤.max(),
                fore.最差日.min() - other.最差日.min(),
                avoid,
                miss,
                share,
                int((daily.mean(0) > 1.0e-7).sum()),
                int((daily.mean(0) < -1.0e-7).sum()),
                *movements.values,
            ]
        )
    for state, events in signals.groupby("状态"):
        raised = events.条件复盘 > BASE + 1.0e-8
        lower = events.条件复盘 < BASE - 1.0e-8
        same = abs(events.整体复盘 - events.条件复盘) < 1.0e-8
        known = events.对照差.notna()
        benefit = (events.条件复盘 - BASE) * events.对照差 * 3.0
        activity.append(
            [
                *lead,
                int(state),
                SCOPE[state],
                len(events),
                events.时间.nunique(),
                int((events.同状态数 >= 8).sum()),
                raised.sum(),
                lower.sum(),
                int((~same).sum()),
                known.sum(),
                int((known & (raised | lower) & (benefit > 1.0e-7)).sum()),
                benefit.sum(),
                events.条件复盘.sum(),
            ]
        )
    return frames, summaries, segments, comparisons, activity, calendar, []


def save(name, columns, values):
    def clean(value):
        if isinstance(value, (float, np.floating)):
            assert math.isfinite(value)
            return round(float(value), 9) or 0.0
        return value

    titles = columns.split()
    path = DIR / (name + ".csv")
    assert all(len(row) == len(titles) for row in values)
    write(path, titles, [[clean(x) for x in row] for row in values])
    return path.name, digest(path)


def main():
    frames = {}
    annual = []
    by_state = []
    paired = []
    usage = []
    monthly = []
    failures = []
    proof = {}
    for year, omit in [*CASES, (2022, 0)]:
        for tier in CAMPAIGNS:
            key = year, omit, tier
            matrix, general, segments, comparisons, activity, calendar, errors = results(*key, proof)
            frames[key] = matrix
            annual.extend(general)
            by_state.extend(segments)
            paired.extend(comparisons)
            usage.extend(activity)
            monthly.extend(calendar)
            failures.extend(errors)
    headline = "年 递补 费用 版本 方案 "
    total = (
        headline
        + "小时 路径 每小时 最低路径 最高路径 最差回撤 最差日 最差小时 波动 平均总敞口 平均净敞口绝对值 平均反弹份额 每小时交易成本 每小时资金费 成交数 部分成交 未成交 "
        + " ".join(EFFECT)
    )
    states = headline + "编号 条件 小时 份额合计 净收益 " + " ".join(FEES)
    controls = (
        "年 递补 费用 版本 对照 小时 每小时增量 改善路径 总路径 回撤变化 最差日变化 每小时减亏 每小时少赚 反弹份额变化 改善天数 恶化天数 "
        + " ".join(EFFECT)
    )
    clock = headline + "月 小时 每小时 盈利路径"
    tables = {
        "annual": (total, annual),
        "states": (states, by_state),
        "pairs": (controls, paired),
        "monthly": (clock, monthly),
        "usage": (
            "年 递补 费用 编号 条件 路径起点数 发生时点 有足够同类样本次数 提高份额 降低份额 对整体复盘有不同指令 有完整结果 信号改善 份额指示收益估计 份额合计",
            usage,
        ),
        "failures": ("年 递补 费用 起点 延迟 版本 名称 失败原因", failures),
    }
    combined = []
    gate = []
    drivers = []
    breakdown = []
    if not failures:
        years = pd.DataFrame(annual, columns=total.split())
        compare = pd.DataFrame(paired, columns=controls.split())
        cases = pd.DataFrame(by_state, columns=states.split())
        stages = pd.DataFrame(monthly, columns=clock.split())
        for tier in CAMPAIGNS:

            def core(df):
                return df[(df.费用 == tier) & (df.年 > 2022) & (df.递补 == 0)]

            a = core(years)
            p = core(compare)
            c = core(cases)
            m = core(stages)
            for k, title in enumerate(LEGEND):
                subset = a[a.版本 == k]
                cycles = m[m.版本 == k]
                assert len(subset) == 4 and subset.小时.sum() == 34896 and len(cycles) == 48

                def avg(field):
                    return np.average(subset[field], weights=subset.小时)

                combined.append(
                    [
                        tier,
                        k,
                        title,
                        avg("每小时"),
                        subset.最差回撤.max(),
                        subset.最差日.min(),
                        subset.最差小时.min(),
                        avg("波动"),
                        avg("平均反弹份额"),
                        avg("平均总敞口"),
                        avg("平均净敞口绝对值"),
                        avg("每小时交易成本"),
                        avg("每小时资金费"),
                        int((cycles.每小时 > 0).sum()),
                        subset.每小时.min(),
                        subset.最低路径.min(),
                    ]
                )
                for label, state in SCOPE.items():
                    now = c[(c.版本 == k) & (c.编号 == label)]
                    old = c[(c.版本 == 0) & (c.编号 == label)]
                    assert len(now) == len(old) == 4
                    matches(now.小时, old.小时)
                    time = now.小时.sum()
                    if time <= 0:
                        continue
                    diff = now.净收益.sum() - old.净收益.sum()
                    breakdown.append(
                        [
                            tier,
                            k,
                            title,
                            state,
                            time,
                            now.份额合计.sum() / time,
                            now.净收益.sum() / time,
                            diff / time,
                            diff / 34896,
                        ]
                    )
            boot = []
            for year in range(2023, 2027):
                d = frames[year, 0, tier]
                gap = np.stack([0.0 * d[0]] + [d[x] - d[z] for x, z in PAIRS])
                boot.append(gap.reshape(len(gap), -1, 24).sum(2))
            for (x, z), interval in zip(PAIRS, bootstrap(boot, 28)[1:], strict=True):
                rows = p[(p.版本 == x) & (p.对照 == z)]

                def weighted(field):
                    return np.average(rows[field], weights=rows.小时)

                rate = weighted("每小时增量")
                matches(interval[0], rate)
                matches(rate, sum(weighted(v) for v in EFFECT))
                left = a[a.版本 == x]
                right = a[a.版本 == z]
                count = int((rows.每小时增量 > 1.0e-8).sum())

                def sensitivity(y, o):
                    d = frames[y, o, tier]
                    return (d[x] - d[z]).mean()

                out = sensitivity(2026, 1)
                earliest = sensitivity(2022, 0)
                dd = left.最差回撤.max() - right.最差回撤.max()
                day = left.最差日.min() - right.最差日.min()
                drivers.append(
                    [
                        tier,
                        x,
                        z,
                        rate,
                        count,
                        dd,
                        day,
                        out,
                        earliest,
                        *interval[1:],
                        rows.改善路径.sum(),
                        rows.总路径.sum(),
                        weighted("每小时减亏"),
                        weighted("每小时少赚"),
                        weighted("反弹份额变化"),
                        *[weighted(v) for v in EFFECT],
                    ]
                )
                if x == 7 and z in (0, 8):
                    accepted = rate > 1.0e-8 and (
                        z != 0 or (count >= 3 and out > 0 and dd <= 1.0 + 1e-7 and day >= -1e-7)
                    )
                    gate.append([tier, x, z, int(accepted)])
    tables["totals"] = (
        "费用 版本 方案 每小时 最差回撤 最差日 最差小时 小时标准差 平均反弹份额 平均总敞口 平均净敞口绝对值 每小时交易成本 每小时资金费 盈利月份 最差年 最差路径",
        combined,
    )
    tables["breakdown"] = (
        "费用 版本 方案 条件 小时 平均反弹份额 每小时 相对原版每小时增量 全程每小时增量贡献",
        breakdown,
    )
    tables["differences"] = (
        "费用 版本 对照 每小时增量 改善年 回撤差 最差日差 递补增量 压力年增量 分组下界 分组上界 多重比较下界 改善路径 总路径 每小时减亏 每小时少赚 份额差 "
        + " ".join(EFFECT),
        drivers,
    )
    tables["gate"] = ("费用 版本 对照 符合", gate)
    files = dict(save(k, *v) for k, v in tables.items())
    passed = not failures and len(gate) == 4 and all(v[-1] for v in gate)
    frozen(
        DIR / "assessment.json",
        dict(
            plan=KEY,
            program=digest(Path(__file__)),
            receipts=proof,
            files=files,
            passed=passed,
            invalid=len(failures),
            note="状态时间为已触发调仓起算的当次最长六小时。超过周期后信号缺失的持有时段归入当时未调仓。账户路径独立核算，未将建议分数计为真实收益。",
        ),
    )
    print(len(annual), len(failures), passed)
    print([row[:6] for row in combined if row[1] in (0, 2, 7, 8)])
    print([row[:12] for row in drivers if row[1] == 7 and row[2] in (0, 8)])


if __name__ == "__main__":
    main()
