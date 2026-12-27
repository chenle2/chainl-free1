from pathlib import Path
import numpy as np
import pandas as pd
from family_review import ROOT, CASES, SOURCE, matches, validated
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write

HOME = ROOT / "funding-drag"
PLAN = "dba9f98b725e2114d28d1e37002a8fe9cc40a68006b3ff490012f5b784bea8c5"
KEYS = ["账户", "起点", "延迟", "方式"]
LEVELS = tuple(range(8))


def read_run(year, omit, tier):
    folder = HOME / f"{tier}-{year}-{omit}"
    signature = read(folder / "verified.json")
    assert (
        signature["plan"] == PLAN
        and digest(SOURCE / "funding_exposure.py") == signature["code"]
        and digest(SOURCE / "paired_engine.py") == signature["engine"]
    )
    assert all(digest(folder / name) == v for name, v in signature["files"].items())
    assert signature["feature"] == digest(ROOT / "strategy-routing" / f"{year}-{omit}.json")
    a = pd.read_csv(folder / "summary.csv")
    c = pd.read_csv(folder / "assets.csv")
    costs = pd.read_csv(folder / "costs.csv")
    for r in (a, c, costs):
        r.rename(columns={"策略": "账户"}, inplace=True)
    errors = pd.read_csv(folder / "errors.csv")
    with np.load(folder / "paths.npz", allow_pickle=False) as data:
        net = data["hourly"]
    assert not a.duplicated(KEYS).any() and len(a) == len(net) == signature["rows"]
    assert len(errors) == signature["failed"] == 0 and len(a) == (432 if tier == "regular" else 288)
    assert len(costs) == len(a) * 12 and not costs.duplicated(KEYS + ["月"]).any()
    assert np.isfinite(net).all()
    matches(a.净收益, net.sum(1))
    matches(a.每小时, net.mean(1))
    matches(a.最差小时, net.min(1))
    matches(a.最差日, net.reshape(len(a), -1, 24).sum(2).min(1))
    matches(a.净收益 + a.交易成本 + a.资金费, a.交易前损益)
    matches(a.调仓额, a.同向增仓额 + a.同向减仓额 + a.建仓换向额 + a.清仓额)
    matches(c.groupby(KEYS).净收益.sum().reindex(a.set_index(KEYS).index), a.净收益)
    matches(costs.groupby(KEYS).交易成本.sum().reindex(a.set_index(KEYS).index), a.交易成本)
    matches(costs.groupby(KEYS).资金费.sum().reindex(a.set_index(KEYS).index), a.资金费)
    matches(costs.groupby(KEYS).成交数.sum().reindex(a.set_index(KEYS).index), a.成交数)
    nav = 10000 + np.column_stack((np.zeros(len(net)), net.cumsum(1)))
    matches(a.最大回撤, 100 * (1.0 - nav / np.maximum.accumulate(nav, axis=1)).max(1))
    assert nav.min() > 0
    for kind in (tier, "direct"):
        v, _, paths, missed, parent = validated(year, omit, kind)
        assert missed.empty and parent in signature["evidence"]
        relevant = v[(v.策略.isin(a.账户.unique())) & (v.启动 < 6) & (v.复投 == 0) & (v.费用 == tier)]
        for i, r in relevant.iterrows():
            ids = a.index[(a.账户 == r.策略) & (a.起点 == r.启动) & (a.延迟 == r.延迟秒) & (a.方式 == 0)]
            assert len(ids) == 1
            matches(net[ids[0]], paths[i])
    return a, c, net, digest(folder / "verified.json")


def summarize(year, omit, tier):
    a, c, net, evidence = read_run(year, omit, tier)
    daily = {}
    details = []
    assets = []
    months = []
    for uid, g in a.groupby("账户"):
        v = g[g.方式 == 0].sort_values(["起点", "延迟"])
        holds = c[c.账户 == uid]
        coins = holds[holds.方式 == 0].groupby("合约").净收益.sum() / len(v)
        before = net[v.index]
        h = before.shape[1]
        samples = []
        for bp in LEVELS:
            q = g[g.方式 == bp].sort_values(["起点", "延迟"])
            prefix = [year, omit, tier, uid, bp]
            assert len(q) == len(v) == (18 if tier == "regular" else 12)
            matches(q[["起点", "延迟"]], v[["起点", "延迟"]])
            diff = net[q.index] - before
            by_day = diff.mean(0).reshape(-1, 24).sum(1)
            samples.append(by_day)
            dates = pd.date_range(f"{year}-01-01", periods=len(by_day))
            parts = pd.Series(by_day).groupby(dates.month).sum()
            months.extend([*prefix, int(k), float(z)] for k, z in parts.items())
            compare = holds[holds.方式 == bp].groupby("合约").净收益.sum() / len(q)
            change = compare.subtract(coins, fill_value=0.0)
            matches(change.sum(), diff.mean() * h)
            assets.extend([*prefix, s, x] for s, x in change.items())

            def delta(k):
                return q[k].mean() - v[k].mean()

            saved = diff[before < 0].sum() / diff.size
            missed = diff[before >= 0].sum() / diff.size
            matches(saved + missed, diff.mean())
            matches(delta("交易前损益") / h - delta("交易成本") / h - delta("资金费") / h, diff.mean())
            details.append(
                [
                    *prefix,
                    len(q),
                    h,
                    q.每小时.mean(),
                    diff.mean(),
                    int((diff.sum(1) > 1.0e-6).sum()),
                    q.最大回撤.mean(),
                    delta("最大回撤"),
                    q.最大回撤.max(),
                    q.最差日.min(),
                    q.最差小时.min(),
                    delta("调仓额") / h,
                    delta("交易成本") / h,
                    delta("资金费") / h,
                    delta("交易前损益") / h,
                    saved,
                    missed,
                    delta("同向调整次数"),
                    (delta("同向增仓额") + delta("同向减仓额")) / h,
                    delta("建仓换向额") / h,
                    delta("清仓额") / h,
                    delta("平均持仓"),
                    delta("未成交额"),
                    int((parts > 1.0e-6).sum()),
                    change.idxmax(),
                    change.max() / h,
                    change.idxmin(),
                    change.min() / h,
                    (change.sum() - change.max()) / h,
                ]
            )
        daily[uid] = np.stack(samples)
    return evidence, details, months, assets, daily


def emit(name, fields, rows):
    assert all(len(r) == len(fields.split()) for r in rows)

    def numeric(v):
        if isinstance(v, (float, np.floating)):
            assert np.isfinite(v)
            return round(float(v), 9) or 0.0
        return v

    out = HOME / (name + ".csv")
    write(out, fields.split(), [[numeric(v) for v in r] for r in rows])
    return out.name, digest(out)


def bootstrap(blocks, width):
    k = blocks[0].shape[0]
    rng = np.random.default_rng(29408 + width)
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


def carry_effects():
    persistence = []
    controls = []
    keys = {}
    for year, omit in CASES:
        earlier = None
        for tier in ("regular", "pressure"):
            store = HOME / f"{tier}-{year}-{omit}"
            witness = read(store / "extras.json")
            assert digest(store / "verified.json") == witness["evidence"]
            assert (
                digest(store / "expensive.csv") == witness["known"]
                and digest(store / "movement.csv") == witness["changed"]
            )
            keys[store.name] = digest(store / "extras.json")
            rows = pd.read_csv(store / "expensive.csv")
            if earlier is not None:
                assert earlier.equals(rows.drop(columns="情景"))
                continue
            earlier = rows.drop(columns="情景")
            assert not rows.duplicated(["账户", "时点", "合约"]).any()
            assert (rows.一日已知费率 < -0.001).all() and (rows.目标权重 < 0).all()
            matches(rows.后续六小时费率 - rows.后续六小时价格变动, rows.空头毛收益率)
            for uid, g in rows.groupby("账户", sort=True):
                for name, d in [
                    ("全部", g),
                    ("一日上涨", g[g.价格变化 > 0]),
                    ("一日未上涨", g[g.价格变化 <= 0]),
                    ("近六小时付费", g[g.六小时已知费率 < 0]),
                ]:
                    if not len(d):
                        continue
                    a = -d.目标权重
                    w = a / a.sum()
                    score = d.空头毛收益率
                    persistence.append(
                        [
                            year,
                            omit,
                            uid,
                            name,
                            len(d),
                            d.时点.str[:10].nunique(),
                            d.合约.nunique(),
                            (d.后续六小时费率 < 0).mean(),
                            (w * d.一日已知费率).sum(),
                            (w * d.后续六小时费率).sum(),
                            (w * d.后续六小时价格变动).sum(),
                            (w * score).sum(),
                            (score > 0).mean(),
                        ]
                    )
            motion = pd.read_csv(store / "movement.csv")
            for uid, g in motion.groupby("策略"):
                indices = g.set_index(["起点", "方式"])
                for phase in range(6):
                    module = indices.loc[phase]
                    assert int(module.loc[0, "改变时段"]) == 0
                    assert module.loc[1, "改变时段"] == module.loc[5, "改变时段"] == module.loc[6, "改变时段"]
                    matches(module.loc[1, "目标变化"], module.loc[5, "目标变化"])
                    matches(module.loc[1, "目标变化"], module.loc[6, "目标变化"])
                controls.extend(
                    [
                        year,
                        omit,
                        uid,
                        int(code),
                        int(sample.有效时段.sum()),
                        int(sample.改变时段.sum()),
                        sample.目标变化.sum(),
                    ]
                    for code, sample in g.groupby("方式", sort=True)
                )
    return persistence, controls, keys


def run():
    assert digest(ROOT / "funding-drag.json") == PLAN
    data = []
    monthlies = []
    instruments = []
    records = {}
    versions = {}
    for year, omit in CASES:
        for tier in ("regular", "pressure"):
            receipt, details, months, coins, daily = summarize(year, omit, tier)
            versions[f"{tier}-{year}-{omit}"] = receipt
            data.extend(details)
            monthlies.extend(months)
            instruments.extend(coins)
            for u, values in daily.items():
                records[year, omit, tier, u] = values
    key = "年 剔除LAB 情景 策略 方式 "
    annual = (
        key
        + "路径 小时 每小时 增量 改善路径 平均回撤 回撤变化 最差回撤 最差日 最差小时 调仓额变化 交易成本变化 资金费变化 交易前变化 原亏损变化 原盈利变化 同向调整次数变化 同向调整金额变化 建仓金额变化 清仓金额变化 平均持仓变化 未成交额变化 改善月 最大增量合约 合约增量 最小增量合约 合约减量 去除最大增量"
    )
    frame = pd.DataFrame(data, columns=annual.split())
    summary = []
    flags = []
    for uid, group in frame.groupby("策略", sort=True):
        for omit in (0, 1):
            for tier in ("regular", "pressure"):
                blocks = [records[y, omit if y == 2026 else 0, tier, uid] for y in range(2023, 2027)]
                bounds = [bootstrap(blocks, w) for w in (7, 28)]
                for i, bp in enumerate(LEVELS):
                    d = group[
                        (group.情景 == tier)
                        & (group.方式 == bp)
                        & ((group.年 < 2026) | (group.剔除LAB == omit))
                    ]
                    assert len(d) == 4

                    def mean(c):
                        return (d[c] * d.小时).sum() / d.小时.sum()

                    matches(mean("增量"), bounds[0][i][0])
                    summary.append(
                        [
                            uid,
                            bp,
                            omit,
                            tier,
                            mean("每小时"),
                            mean("增量"),
                            int((d.增量 > 1.0e-8).sum()),
                            d.回撤变化.max(),
                            d.平均回撤.mean(),
                            d.最差日.min(),
                            mean("交易成本变化"),
                            mean("资金费变化"),
                            mean("交易前变化"),
                            mean("原亏损变化"),
                            mean("原盈利变化"),
                            mean("同向调整金额变化"),
                            mean("去除最大增量"),
                            *bounds[0][i][1:],
                            *bounds[1][i][1:],
                        ]
                    )
        for bp in LEVELS[1:]:
            direct = [r for r in summary if r[0] == uid and r[1] == bp and not r[2]]
            margin = min(r[5] for r in direct)
            winners = min(r[6] for r in direct)
            selected = group[group.方式 == bp]
            alternate = selected[selected.剔除LAB == 1].增量.min()
            risk = selected.回撤变化.max()
            flags.append(
                [
                    uid,
                    bp,
                    margin,
                    winners,
                    alternate,
                    risk,
                    int(margin > 0 and winners >= 3 and alternate > 0 and risk <= 1.0),
                    "主要" if bp == 1 else "探索",
                ]
            )
    score = "策略 方式 剔除LAB 情景 每小时 增量 改善年 最高回撤增幅 平均回撤 最差日 交易成本变化 资金费变化 交易前变化 原亏损变化 原盈利变化 同向调整金额变化 去除最大增量 七日下限 七日上限 七日多重比较下限 二十八日下限 二十八日上限 二十八日多重比较下限"
    files = dict(
        [
            emit("annual", annual, data),
            emit("months", key + "月 净增量", monthlies),
            emit("contracts", key + "合约 净增量", instruments),
            emit("summary", score, summary),
            emit(
                "decisions",
                "策略 方式 最低增量 改善年最低值 递补后增量最低值 回撤增幅最大值 通过 类别",
                flags,
            ),
        ]
    )
    evidence, controls, record = carry_effects()
    files.update(
        dict(
            [
                emit(
                    "conditions",
                    "年 剔除LAB 策略 场景 次数 天数 合约数 后续空头付费比例 历史一日费率 后续六小时费率 后续价格涨跌幅 空头费后价格收益率 正收益占比",
                    evidence,
                ),
                emit("activity", "年 剔除LAB 策略 方式 有效时段 有变动时段 调整绝对量", controls),
            ]
        )
    )
    comparison = []
    for uid, obs in frame.groupby("策略"):
        for tier in ("regular", "pressure"):
            a = obs[(obs.情景 == tier) & (obs.剔除LAB == 0)]

            def time_mean(mode, column):
                c = a[a.方式 == mode]
                return (c[column] * c.小时).sum() / c.小时.sum()

            for code in LEVELS[1:]:
                comparison.append(
                    [
                        uid,
                        tier,
                        code,
                        time_mean(code, "每小时"),
                        time_mean(code, "增量"),
                        time_mean(code, "增量") - time_mean(5, "增量"),
                        time_mean(code, "增量") - time_mean(6, "增量"),
                    ]
                )
    files.update(
        dict([emit("benchmark", "策略 情景 方式 每小时 增量 相对空头缩减 相对全组合缩减", comparison)])
    )
    frozen(
        HOME / "conclusion.json",
        dict(plan=PLAN, code=digest(Path(__file__)), files=files, sources=versions, signals=record),
    )
    print(len(data), len(summary), len(flags))
    print([(r[0], r[1], round(r[2], 5), r[-1]) for r in flags if r[-2]])


if __name__ == "__main__":
    run()
