from pathlib import Path
import sys
import numpy as np
import pandas as pd
from family_review import validated, CASES, SOURCE, ROOT, matches
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from rebalance_report import bootstrap

REGISTRY = {
    "slow-average": (
        "f2eaf7ee4c259f571ed963853c7229a614b2eef468137bde865cfb2f72dfc8a3",
        "clock_average.py",
        3,
        2,
    ),
    "scoring-window": (
        "a1aa995d548a5652700a6481653809feee97ce0ed08589fd2b64afa813a770ff",
        "window_replay.py",
        5,
        1,
    ),
}
INDEX = ["策略", "复投", "方式", "起点", "延迟"]
PAIR = ("base-relative", "regime-half")


def verified(study, y, o, tier):
    checksum, script, ways, settings = REGISTRY[study]
    store = ROOT / study / f"{tier}-{y}-{o}"
    m = read(store / "verified.json")
    proof = read(store / "references.json")
    assert (
        m["plan"] == checksum
        and m["code"] == digest(SOURCE / script)
        and m["engine"] == digest(SOURCE / "paired_engine.py")
    )
    assert digest(store / "verified.json") == proof["ledger"]
    assert all(digest(store / k) == v for k, v in m["files"].items())
    source, _, actual, failures, reference = validated(y, o, tier)
    assert failures.empty and proof["benchmark"] == reference
    if study == "slow-average":
        assert proof["clocks"] == [
            digest(ROOT / "slow-schedule" / f"{y}-{o}-{i}" / "verified.json") for i in (0, 1)
        ]
    else:
        assert proof["clocks"] == digest(ROOT / "score-inputs" / f"{y}-{o}.json")
    r = pd.read_csv(store / "summary.csv")
    c = pd.read_csv(store / "assets.csv")
    e = pd.read_csv(store / "errors.csv")
    costs = pd.read_csv(store / "costs.csv")
    with np.load(store / "paths.npz", allow_pickle=False) as records:
        net = records["hourly"]
    assert len(e) == m["failed"] and len(r) == m["rows"] == len(net)
    n = 18 if tier == "regular" else 12
    assert len(e) + len(r) == n * ways * settings * 2
    assert not r.duplicated(INDEX).any() and len(costs) == 12 * len(r)
    assert set(r.策略) == set(PAIR) and set(r.方式) <= set(range(ways))
    assert np.isfinite(net).all()
    matches(net.sum(1), r.净收益)
    matches(net.mean(1), r.每小时)
    matches(net.reshape(len(net), -1, 24).sum(2).min(1), r.最差日)
    equity = 10000.0 + np.column_stack((np.zeros(len(r)), net.cumsum(1)))
    matches(100.0 * (1.0 - equity / np.maximum.accumulate(equity, axis=1)).max(1), r.最大回撤)
    assert equity.min() > 0
    matches(c.groupby(INDEX).净收益.sum().reindex(r.set_index(INDEX).index), r.净收益)
    for col in ("成交数", "交易成本", "资金费"):
        matches(costs.groupby(INDEX)[col].sum().reindex(r.set_index(INDEX).index), r[col])
    for i, row in r[r.方式 == 0].iterrows():
        index = source.index[
            (source.策略 == row.策略)
            & (source.复投 == row.复投)
            & (source.启动 == row.起点)
            & (source.延迟秒 == row.延迟)
        ]
        assert len(index) == 1
        matches(net[i], actual[index[0]])
    return r, c, net, n, e.values.tolist(), digest(store / "references.json")


def compare(study, y, o, tier):
    r, assets, net, n, errors, ref = verified(study, y, o, tier)
    duration = net.shape[1]
    dates = pd.date_range(f"{y}-01-01", periods=duration // 24)
    results = []
    monthly = []
    by_day = {}
    for (name, cap), a in r.groupby(["策略", "复投"], sort=True):
        x = assets[(assets.策略 == name) & (assets.复投 == cap)]
        base = a[a.方式 == 0].sort_values(["起点", "延迟"])
        assert len(base) == n
        before = x[x.方式 == 0].groupby("合约").净收益.sum() / n
        direct = net[base.index]
        for mode, g in a.groupby("方式", sort=True):
            if len(g) != n:
                continue
            q = g.sort_values(["起点", "延迟"])
            item = r[(r.策略 == PAIR[0]) & (r.复投 == cap) & (r.方式 == mode)].sort_values(["起点", "延迟"])
            if len(item) != n:
                continue
            start = [y, o, tier, name, cap, mode, q.方案.iloc[0]]
            paths = net[q.index]
            matches(q[["起点", "延迟"]], base[["起点", "延迟"]])
            matches(q[["起点", "延迟"]], item[["起点", "延迟"]])
            diff = paths - direct
            common = paths - net[item.index]
            events = diff.mean(0).reshape(-1, 24).sum(1)
            by_day[name, cap, mode] = events
            phases = pd.Series(events).groupby(dates.month).sum()
            monthly.extend([*start, int(m), value] for m, value in phases.items())
            after = x[x.方式 == mode].groupby("合约").净收益.sum() / n
            coin = after.subtract(before, fill_value=0.0)
            matches(coin.sum(), events.sum())

            def difference(key):
                return q[key].mean() - base[key].mean()

            fee = difference("交易成本") / duration
            funding = difference("资金费") / duration
            raw = diff.mean() + fee + funding
            better = diff[direct < 0].sum() / diff.size
            loss = diff[direct >= 0].sum() / diff.size
            matches(better + loss, diff.mean())
            results.append(
                [
                    *start,
                    n,
                    duration,
                    paths.mean(),
                    diff.mean(),
                    common.mean(),
                    int((diff.mean(1) > 1.0e-8).sum()),
                    q.最大回撤.mean(),
                    difference("最大回撤"),
                    q.最大回撤.max(),
                    q.最差日.min(),
                    q.最差小时.min(),
                    q.平均持仓.mean(),
                    (q.每小时 / q.平均持仓).mean() * 10000,
                    difference("平均持仓"),
                    difference("调仓额") / duration,
                    fee,
                    funding,
                    raw,
                    better,
                    loss,
                    int((phases > 1.0e-7).sum()),
                    coin.idxmax(),
                    coin.max() / duration,
                    (coin.sum() - coin.max()) / duration,
                ]
            )
    return results, monthly, by_day, errors, ref


def save(folder, name, cols, rows):
    def cast(v):
        if isinstance(v, (float, np.floating)):
            assert np.isfinite(v)
            return round(float(v), 8) or 0.0
        return v

    target = folder / (name + ".csv")
    assert all(len(r) == len(cols.split()) for r in rows)
    write(target, cols.split(), [[cast(v) for v in row] for row in rows])
    return target.name, digest(target)


def main(study):
    checksum, _, _, _ = REGISTRY[study]
    assert digest(ROOT / (study + ".json")) == checksum
    home = ROOT / study
    annual = []
    calendar = []
    errors = []
    data = {}
    sources = {}
    for y, o in CASES:
        for tier in ("regular", "pressure"):
            observations, monthly, parts, missing, signature = compare(study, y, o, tier)
            annual.extend(observations)
            calendar.extend(monthly)
            for key, values in parts.items():
                data[(y, o, tier, *key)] = values
            errors.extend(missing)
            sources[f"{tier}-{y}-{o}"] = signature
    prefix = "年 剔除LAB 情景 策略 复投 方式 方案 "
    keys = (
        prefix
        + "路径 小时 每小时 增量 比同方式原组合 改善路径 平均回撤 回撤变化 最差回撤 最差日 最差小时 平均持仓 单位持仓收益 持仓变化 调仓额变化 交易成本变化 资金费变化 市场损益变化 原亏损变化 原持平盈利变化 改善月 最大合约 合约增量 去首项增量"
    )
    frame = pd.DataFrame(annual, columns=keys.split())
    rows = []
    criteria = []
    for (name, cap), items in frame.groupby(["策略", "复投"], sort=True):
        valid = sorted(mode for mode, q in items.groupby("方式") if len(q) == 10)
        assert valid[0] == 0
        for o in (0, 1):
            for tier in ("regular", "pressure"):
                panels = [
                    np.stack([data[y, o if y == 2026 else 0, tier, name, cap, mode] for mode in valid])
                    for y in range(2023, 2027)
                ]
                bounds = bootstrap(panels, 28) if len(valid) > 1 else [(0.0, 0.0, 0.0, 0.0)]
                for mode, (point, lo, hi, control) in zip(valid, bounds, strict=True):
                    g = items[
                        (items.方式 == mode)
                        & (items.情景 == tier)
                        & ((items.年 < 2026) | (items.剔除LAB == o))
                    ]

                    def avg(k):
                        return (g[k] * g.小时).sum() / g.小时.sum()

                    matches(point, avg("增量"))
                    rows.append(
                        [
                            name,
                            cap,
                            tier,
                            o,
                            mode,
                            g.方案.iloc[0],
                            avg("每小时"),
                            point,
                            avg("比同方式原组合"),
                            int((g.增量 > 1.0e-8).sum()),
                            g.平均回撤.mean(),
                            g.回撤变化.max(),
                            g.最差回撤.max(),
                            g.最差日.min(),
                            avg("平均持仓"),
                            avg("单位持仓收益"),
                            avg("交易成本变化"),
                            avg("资金费变化"),
                            avg("市场损益变化"),
                            avg("原亏损变化"),
                            avg("原持平盈利变化"),
                            g.改善月.sum(),
                            avg("去首项增量"),
                            lo,
                            hi,
                            control,
                        ]
                    )
        for mode in valid[1:]:
            selected = [r for r in rows if r[0] == name and r[1] == cap and r[3] == 0 and r[4] == mode]
            included = items[items.方式 == mode]
            effect = min(r[7] for r in selected)
            wins = min(r[9] for r in selected)
            reserve = included[included.剔除LAB == 1].增量.min()
            risk = included.回撤变化.max()
            passed = int(effect > 0 and wins >= 3 and reserve > 0 and risk <= 1.0)
            criteria.append([name, cap, mode, selected[0][5], effect, wins, reserve, risk, passed])
    metrics = "策略 复投 情景 剔除LAB 方式 方案 每小时 增量 比同方式原组合 改善年 平均回撤 最大回撤增幅 最差回撤 最差日 平均持仓 单位持仓收益 交易成本变化 资金费变化 市场损益变化 原亏损变化 原持平盈利变化 改善月 去首项增量 28日下限 28日上限 同时比较下限"
    files = dict(
        [
            save(home, "annual", keys, annual),
            save(home, "calendar", prefix + "月 增量", calendar),
            save(home, "summary", metrics, rows),
            save(home, "errors", "年 剔除LAB 情景 策略 复投 方式 方案 起点 延迟 问题", errors),
            save(
                home,
                "admission",
                "策略 复投 方式 方案 最小增量 改善年数 递补增量 回撤最大增幅 达标",
                criteria,
            ),
        ]
    )
    frozen(
        home / "conclusion.json",
        dict(rule=checksum, author=digest(Path(__file__)), sources=sources, files=files, failed=len(errors)),
    )
    print(study, len(annual), len(rows), len(errors), [r[:3] for r in criteria if r[-1]])
    print(
        [
            (r[0], r[4], round(r[6], 4), round(r[7], 5))
            for r in rows
            if not r[1] and r[2] == "regular" and not r[3]
        ]
    )


if __name__ == "__main__":
    main(sys.argv[1])
