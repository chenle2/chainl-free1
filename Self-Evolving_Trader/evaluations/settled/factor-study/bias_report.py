from pathlib import Path
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from family_review import CASES, SOURCE, matches, validated
from route_training import GROUPS
from bias_training import METHOD as RULE, OUT as HOME, VERSIONS, approved_inputs as check


def load(year, omit, tier):
    key = f"{year}-{omit}"
    folder = HOME / (tier + "-" + key)
    record = read(folder / "verified.json")
    assert record["rule"] == RULE and record["code"] == digest(SOURCE / "bias_replay.py")
    assert record["forecast"] == digest(HOME / (key + ".json"))
    assert all(digest(folder / f) == v for f, v in record["files"].items())
    table = pd.read_csv(folder / "paths.csv")
    coins = pd.read_csv(folder / "assets.csv")
    errors = pd.read_csv(folder / "errors.csv")
    assert record["failed"] == len(errors)
    assert len(table) == record["rows"] and len(table) + len(errors) == (144 if tier == "regular" else 96)
    keys = ["启动", "延迟", "版本"]
    assert not table.duplicated(keys).any()
    with np.load(folder / "hourly.npz", allow_pickle=False) as saved:
        net = saved["net"]
    assert np.isfinite(net).all() and len(net) == len(table)
    matches(net.sum(1), table.净收益)
    matches(net.mean(1), table.每小时)
    matches(coins.groupby(keys).净收益.sum().reindex(table.set_index(keys).index), table.净收益)
    nav = 10000.0 + np.column_stack((np.zeros(len(net)), net.cumsum(1)))
    assert nav.min() > 0.0
    matches(100 * (1.0 - nav / np.maximum.accumulate(nav, axis=1)).max(1), table.最大回撤)
    matches(net.reshape(len(table), -1, 24).sum(2).min(1), table.最差日)
    assert not len(errors), "需要先核对未完成的回放"
    info = read(HOME / (key + ".json"))
    assert digest(HOME / (key + ".npz")) == info["values"]
    with np.load(HOME / (key + ".npz"), allow_pickle=False) as data:
        choices = data["actions"]
    base = table[table.版本 == 0].set_index(["启动", "延迟"]).sort_index()
    pos = table[table.版本 == 0].sort_values(["启动", "延迟"]).index
    anchor, _, raw, missing, proof = validated(year, omit, tier)
    assert missing.empty and proof == record["baseline"]
    selected = anchor.query("策略=='regime-half' and 复投==0").sort_values(["启动", "延迟秒"])
    matches(raw[selected.index], net[pos])
    dates = pd.date_range(f"{year}-01-01", periods=net.shape[1] // 24)
    details = []
    monthly = []
    outcomes = []
    release = []
    daily = []
    for idx, label in enumerate(VERSIONS):
        g = table[table.版本 == idx].sort_values(["启动", "延迟"])
        m = g.set_index(["启动", "延迟"])
        assert m.index.equals(base.index)
        steps = net[g.index]
        gap = steps - net[pos]
        matches(gap.mean(1), m.每小时增量)
        daily.append(gap.mean(0).reshape(-1, 24).sum(1))
        diff = m.每小时 - base.每小时
        cost = m.交易成本 - base.交易成本
        funded = m.资金费 - base.资金费
        length = steps.shape[1]
        prefix = [year, omit, tier, idx, label]
        delta = pd.Series(daily[-1], index=dates)
        parts = delta.groupby(delta.index.month).sum()
        saved = m.原亏损时段变化.mean() / length
        missed = m.原盈利或持平时段变化.mean() / length
        matches(saved + missed, diff.mean())
        average = diff.mean() + (cost + funded).mean() / length
        details.append(
            [
                *prefix,
                len(g),
                length,
                m.每小时.mean(),
                diff.mean(),
                int((diff > 1.0e-8).sum()),
                m.最大回撤.mean(),
                (m.最大回撤 - base.最大回撤).mean(),
                m.最大回撤.max(),
                m.最差日.min(),
                m.最差小时.min(),
                m.平均持仓.mean(),
                (m.调仓额 - base.调仓额).mean() / length,
                cost.mean() / length,
                funded.mean() / length,
                saved,
                missed,
                average,
                int((parts > 1.0e-8).sum()),
                int(m.改动批次.sum()),
                m.成交数.sum(),
                m.最高敞口权益比.max(),
            ]
        )
        monthly.extend(
            [*prefix, int(month), int((dates.month == month).sum() * 24), float(amount)]
            for month, amount in parts.items()
        )
        outcomes.extend(
            [
                *prefix,
                int(r.启动),
                int(r.延迟),
                int(r.小时),
                r.每小时,
                r.每小时增量,
                r.最大回撤,
                float(r.最大回撤 - base.loc[(r.启动, r.延迟), "最大回撤"]),
            ]
            for r in g.itertuples()
        )
        by_action = []
        for row, j in enumerate(g.index):
            phase = int(table.loc[j, "启动"])
            end = dates.to_period("M").repeat(24)
            event = np.arange(length)
            position = event - ((event - phase) % 6)
            active = (position >= 0) & (end[np.maximum(position, 0)] == end)
            action = np.where(active, choices[np.maximum(0, position), idx], -1)
            assert (abs(gap[row, ~active]) < 1.0e-7).all()
            by_action.append([gap[row, action == k].sum() for k in range(5)])
        means = np.mean(by_action, axis=0)
        matches(means.sum(), diff.mean() * length)
        for col, s in enumerate(GROUPS):
            release.append([*prefix, s, int((choices[:, idx] == col).sum()), means[col], means[col] / length])
    return details, monthly, outcomes, release, np.stack(daily), digest(folder / "verified.json")


def bootstrap(blocks, width):
    k = blocks[0].shape[0]
    rng = np.random.default_rng(672004 + width)
    delta = np.zeros((3000, k))
    length = 0
    for section in blocks:
        size = section.shape[1]
        length += size
        samples = (size + width - 1) // width
        centers = rng.integers(0, size, (len(delta), samples))
        idx = (centers[:, :, None] + np.arange(width)) % size
        index = idx.reshape(len(delta), -1)[:, :size]
        for j in range(k):
            delta[:, j] += section[j][index].sum(1)
    raw = np.hstack(blocks).mean(1) / 24
    error = delta / (24 * length) - raw
    sigma = error.std(0, ddof=1)
    lower, upper = np.quantile(error, [0.025, 0.975], axis=0)
    bound = np.quantile((error[:, 1:] / np.maximum(1.0e-12, sigma[1:])).max(1), 0.95)
    return [(raw[i], raw[i] - upper[i], raw[i] - lower[i], raw[i] - sigma[i] * bound) for i in range(k)]


def summarize(a, daily):
    stats = []
    alerts = []
    for omit in (0, 1):
        d = a[(a.年 < 2026) | (a.剔除LAB == omit)]
        for tier in ("regular", "pressure"):
            g = d[d.情景 == tier]
            blocks = [daily[y, omit if y == 2026 else 0, tier] for y in (2025, 2026)]
            ranges = {w: bootstrap(blocks, w) for w in (7, 28)}
            for i, name in enumerate(VERSIONS):
                group = g[g.版本 == i]
                assert len(group) == 2
                w = group.小时 / group.小时.sum()

                def avg(col):
                    return (group[col] * w).sum()

                for width, tests in ranges.items():
                    matches(avg("增量"), tests[i][0])
                stats.append(
                    [
                        omit,
                        tier,
                        i,
                        name,
                        avg("每小时"),
                        avg("增量"),
                        int((group.增量 > 1.0e-8).sum()),
                        group.回撤变化.max(),
                        group.平均回撤.mean(),
                        group.最差日.min(),
                        avg("调仓额变化"),
                        avg("交易成本变化"),
                        avg("资金费变化"),
                        avg("原亏损增量"),
                        avg("原盈利持平增量"),
                        avg("交易前增量"),
                        group.改善月.sum(),
                        group.改善路径.sum(),
                        *ranges[7][i][1:],
                        *ranges[28][i][1:],
                    ]
                )
    for i in range(1, len(VERSIONS)):
        g = a[a.版本 == i]
        totals = [r for r in stats if r[2] == i]
        wins = min(r[6] for r in totals)
        worst = g.增量.min()
        without = g[(g.年 == 2026) & (g.剔除LAB == 1)].增量.min()
        risk = g.回撤变化.max()
        issues = []
        if worst <= 0:
            issues.append("逐年每小时增量")
        if wins < 2:
            issues.append("改善年份")
        if without <= 0:
            issues.append("递补后当年增量")
        if risk > 1.0:
            issues.append("年度平均最大回撤")
        alerts.append([i, VERSIONS[i], worst, wins, without, risk, int(not issues), "、".join(issues)])
    return stats, alerts


def save(file, header, table):
    assert all(len(row) == len(header.split()) for row in table)
    target = HOME / (file + ".csv")

    def clean(v):
        if isinstance(v, (float, np.floating)):
            assert np.isfinite(v)
            return round(float(v), 8) or 0.0
        return v

    write(target, header.split(), [[clean(v) for v in row] for row in table])
    return target.name, digest(target)


def main():
    check()
    data, monthly, paths, actions = [], [], [], []
    daily = {}
    sources = {}
    for y, o in CASES[2:]:
        for tier in ("regular", "pressure"):
            a, b, c, d, e, f = load(y, o, tier)
            data.extend(a)
            monthly.extend(b)
            paths.extend(c)
            actions.extend(d)
            daily[y, o, tier] = e
            sources[f"{tier}-{y}-{o}"] = f
    prefix = "年 剔除LAB 情景 版本 方式 "
    annual = (
        prefix
        + "路径 小时 每小时 增量 改善路径 平均回撤 回撤变化 最差回撤 最差日 最差小时 平均持仓 调仓额变化 交易成本变化 资金费变化 原亏损增量 原盈利持平增量 交易前增量 改善月 改动批次 成交数 最高敞口权益比"
    )
    summary = "剔除LAB 情景 版本 方式 每小时 增量 改善年 最高回撤增幅 平均回撤 最差日 调仓额变化 交易成本变化 资金费变化 原亏损增量 原盈利持平增量 交易前增量 改善月 改善路径 七日下限 七日上限 七日多重比较下限 二十八日下限 二十八日上限 二十八日多重比较下限"
    stats, alerts = summarize(pd.DataFrame(data, columns=annual.split()), daily)
    contents = dict(
        [
            save("annual", annual, data),
            save("comparison", summary, stats),
            save("months", prefix + "月 小时 增量", monthly),
            save("pairs", prefix + "起点 延迟 小时 每小时 增量 回撤 变动", paths),
            save("actions", prefix + "策略 使用次数 当段增量 每小时增量", actions),
            save(
                "decisions",
                "版本 方式 最低年度增量 改善年最低值 剔除LAB后最低增量 回撤最大增幅 通过 未通过条件",
                alerts,
            ),
        ]
    )
    frozen(
        HOME / "conclusion.json",
        dict(method=RULE, script=digest(Path(__file__)), files=contents, inputs=sources),
    )
    print(len(data), len(monthly), len(paths), len(actions))
    print([(r[2], round(r[5], 5), r[6], round(r[7], 3)) for r in stats if r[:2] == [0, "regular"]])
    print([r[:2] for r in alerts if r[-2]])


if __name__ == "__main__":
    main()
