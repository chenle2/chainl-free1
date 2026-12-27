from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from family_review import ROOT, SOURCE, CASES, matches
from rebalance_report import bootstrap

SOURCE_PLAN = "93a5d83ccc9d4f01514315f344e7d22770e76181edab2fdbd868a93c87a1d240"
HOME = ROOT / "net-positions-budget"
KEY = ["起点", "延迟", "版本"]
TERMS = "方向贡献 选币贡献 仓位贡献 成本影响 资金费影响 退出准备影响".split()
EARLY = ROOT / "stress-2022/sizing"
LABEL = "年 递补 情景 版本 方案"


def verify(y, o, tier):
    source = HOME / f"{tier}-{y}-{o}"
    identity = source / "manifest.json"
    information = read(identity)
    assert information["design"] == SOURCE_PLAN == digest(ROOT / "net-positions-budget.json")
    assert information["source"] == digest(SOURCE / "shared_ledger.py") and information["engine"] == digest(
        SOURCE / "combine_volumes.py"
    )
    assert all(digest(source / name) == code for name, code in information["files"].items())
    accounts = pd.read_csv(source / "table.csv")
    failures = pd.read_csv(source / "missing.csv")
    compare = pd.read_csv(source / "controls.csv")
    diagnostic = pd.read_csv(source / "diagnostic.csv")
    count = 18 if tier == "regular" else 12
    assert len(accounts) == information["records"] and len(failures) == information["failed"]
    assert len(accounts) + len(failures) == 10 * count and len(compare) == 2 * count
    assert not accounts.duplicated(KEY).any()
    assert (accounts.年 == y).all() and (accounts.递补 == o).all() and (accounts.情景 == tier).all()
    assert compare.最大净收益差.abs().max() < 1e-6 and compare.成本差.abs().max() < 1.0e-6
    with np.load(source / "series.npz", allow_pickle=False) as data:
        net = data["net"]
    assert net.shape == (len(accounts), {2022: 8760, 2023: 8760, 2024: 8784, 2025: 8760, 2026: 8592}[y])
    matches(net.sum(1), accounts.净收益)
    matches(net.mean(1), accounts.每小时)
    matches(net.min(1), accounts.最差小时)
    matches(net.reshape(len(net), -1, 24).sum(2).min(1), accounts.最差日)
    matches(accounts[TERMS].sum(1), accounts.每小时)
    matches(-(accounts.成本影响 + accounts.退出准备影响) * net.shape[1], accounts.交易成本)
    values = 10000.0 + np.c_[np.zeros(len(net)), net.cumsum(1)]
    assert values.min() > 0
    matches((100.0 * (1.0 - values / np.maximum.accumulate(values, axis=1))).max(1), accounts.最大回撤)
    accounts["最差三十日"] = (values[:, 720:] - values[:, :-720]).min(1)
    index = accounts.reset_index().set_index(KEY)["index"]
    for r in diagnostic.itertuples():
        i = 5 if r.版本 == 8 else 7
        left, right = index[r.起点, r.延迟, i], index[r.起点, r.延迟, 6]
        combined = index[r.起点, r.延迟, r.版本]
        matches(net[left] + net[right], net[combined])
        assert r.重复使用成交量 <= r.同侧相同分钟
        assert r.相互抵消金额均值 >= -1.0e-7
    old = pd.read_csv(EARLY / "accounts.csv") if y == 2022 else None
    for lag in sorted(set(compare.延迟)):
        if y == 2022:
            with np.load(EARLY / "roll.npz", allow_pickle=False) as z:
                path = z["net"].reshape(-1)
                bounds = np.arange(0, len(path) + 1, 8760)
            prior = old[(old.情景 == tier) & (old.延迟 == lag)].rename(
                columns={"资金上限": "上限", "启动": "起点"}
            )
        else:
            original = ROOT / f"capacity-check/{tier}-{lag}"
            with np.load(original / "hours.npz", allow_pickle=False) as q:
                path = q["values"]
                bounds = q["offsets"]
            full = pd.read_csv(original / "accounts.csv")
            prior = full[(full.年 == y) & (full.剔除LAB == o) & (full.本金 == 10000) & (full.跨年 == 0)]
        for uid, name, limit in ((6, "relative-ratio-buffer", 5000), (7, "regime-half", 2500)):
            subset = prior[(prior.策略 == name) & (prior.上限 == limit)]
            assert len(subset) == 6
            for k, r in subset.iterrows():
                idx = index[int(r.起点), lag, uid]
                matches(path[bounds[k] : bounds[k + 1]], net[idx])
    return accounts, diagnostic, failures, net, digest(identity)


def summarize(y, o, tier):
    a, d, f, net, proof = verify(y, o, tier)
    count = 18 if tier == "regular" else 12
    annual = []
    monthly = []
    comparison = []
    paired = {}
    history = {}
    columns = pd.date_range(f"{y}-01-01", periods=net.shape[1], freq="h")
    for uid in range(10):
        subject = a[a.版本 == uid].sort_values(["起点", "延迟"])
        if len(subject) != count:
            continue
        history[uid] = subject
        raw = net[subject.index]
        paired[uid] = raw.mean(0).reshape(-1, 24).sum(1)
        prefix = [y, o, tier, uid, subject.方案.iloc[0]]
        annual.append(
            [
                *prefix,
                count,
                raw.shape[1],
                raw.mean(),
                subject.每小时.min(),
                subject.每小时.max(),
                subject.最大回撤.mean(),
                subject.最大回撤.max(),
                subject.最差日.min(),
                subject.最差三十日.min(),
                subject.最差小时.min(),
                subject.交易成本.mean() / raw.shape[1],
                subject.资金费净支出.mean() / raw.shape[1],
                subject.平均持仓.mean(),
                subject.成交数.mean(),
                subject.未成交.sum(),
                subject.峰值名义敞口占权益.max(),
                subject.总敞口超过权益时数.sum(),
                *subject[TERMS].mean().values,
            ]
        )
        for month in range(1, 13):
            monthly.append([*prefix, month, raw[:, columns.month == month].mean()])
    for uid in (8, 9):
        if uid not in history or 0 not in history:
            continue
        joint, distinct = history[0], history[uid]
        assert np.array_equal(joint[KEY[:2]].values, distinct[KEY[:2]].values)
        diagnostic = d[d.版本 == uid].sort_values(["起点", "延迟"])
        assert len(diagnostic) == count
        delta = joint[TERMS].mean() - distinct[TERMS].mean()
        gain = joint.每小时.mean() - distinct.每小时.mean()
        assert abs(gain - delta.sum()) < 1.0e-6
        valid = (diagnostic.重复使用成交量 == 0) & (diagnostic.超过共同仓位限制 == 0)
        comparison.append(
            [
                y,
                o,
                tier,
                uid,
                count,
                int(valid.sum()),
                gain,
                float(delta.iloc[:3].sum()),
                float(delta.iloc[3]),
                float(delta.iloc[4]),
                float(delta.iloc[5]),
                joint.最大回撤.max() - distinct.最大回撤.max(),
                joint.最差日.min() - distinct.最差日.min(),
                int(diagnostic.重复使用成交量.sum()),
                int(diagnostic.超过共同仓位限制.sum()),
                diagnostic.相互抵消金额均值.mean(),
            ]
        )
    return annual, monthly, comparison, paired, f.values.tolist(), proof


def save(key, columns, rows):
    out = HOME / (key + ".csv")
    labels = columns.split()
    assert all(len(r) == len(labels) for r in rows), (key, len(labels), len(rows[0]))

    def norm(x):
        if isinstance(x, (float, np.floating)):
            assert math.isfinite(x)
            return round(float(x), 8) or 0.0
        return x

    write(out, labels, [[norm(v) for v in row] for row in rows])
    return out.name, digest(out)


def main():
    refs = {}
    years = []
    months = []
    controls = []
    failures = []
    simulations = {}
    verdict = []
    summary = []
    totals = []
    header = (
        LABEL
        + " 路径 时长 每小时 最弱路径 最强路径 平均回撤 最差回撤 最差日 最差三十日 最差小时 交易成本 资金费净支出 平均持仓 平均成交数 未成交 最高持仓权益比 超权益小时 "
        + " ".join(TERMS)
    )
    for tier in ("regular", "pressure"):
        for y, o in (*CASES, (2022, 0)):
            annual, data, pairs, paths, missing, source = summarize(y, o, tier)
            refs[f"{tier}-{y}-{o}"] = source
            years.extend(annual)
            months.extend(data)
            controls.extend(pairs)
            failures.extend(missing)
            simulations[tier, y, o] = paths
        a = pd.DataFrame(years, columns=header.split())
        active = a[(a.情景 == tier) & (a.递补 == 0) & (a.年 > 2022)]
        for code in range(10):
            v = active[active.版本 == code]
            if len(v) != 4:
                continue

            def weighted(k):
                return np.average(v[k], weights=v.时长)

            totals.append(
                [
                    tier,
                    code,
                    v.方案.iloc[0],
                    weighted("每小时"),
                    v.每小时.min(),
                    v.最弱路径.min(),
                    v.最差回撤.max(),
                    v.最差日.min(),
                    v.最差三十日.min(),
                    weighted("交易成本"),
                    weighted("资金费净支出"),
                    weighted("平均持仓"),
                    weighted("平均成交数"),
                    v.未成交.sum(),
                    v.最高持仓权益比.max(),
                    v.超权益小时.sum(),
                    int(v.路径.sum()),
                ]
            )
        for i, j in ((0, 8), (0, 9), (0, 1), (0, 2), (0, 3), (4, 7), (4, 6)):
            keys = [(tier, k, 0) for k in range(2023, 2027)]
            if any(i not in simulations[x] or j not in simulations[x] for x in keys + [(tier, 2026, 1)]):
                continue
            left = active[active.版本 == i].set_index("年")
            right = active[active.版本 == j].set_index("年")
            benefit = left.每小时 - right.每小时
            dd = left.最差回撤 - right.最差回撤
            before = a[(a.年 == 2026) & (a.递补 == 1) & (a.情景 == tier)].set_index("版本")
            dropped = before.每小时[i] - before.每小时[j]
            blocks = []
            for x in keys:
                section = simulations[x]
                blocks.append(np.vstack((np.zeros_like(section[i]), section[i] - section[j])))
            rate, lo, hi, _ = bootstrap(blocks, 28)[1]
            selected = bool(
                rate > 0
                and (benefit > 1.0e-8).sum() >= 3
                and dropped > 0
                and dd.max() <= 1.0
                and not failures
            )
            if i == 0 and j == 8:
                verdict.append(selected)
            summary.append(
                [
                    tier,
                    i,
                    j,
                    rate,
                    int((benefit > 1.0e-8).sum()),
                    dropped,
                    dd.max(),
                    left.最差回撤.max() - right.最差回撤.max(),
                    lo,
                    hi,
                    int(selected),
                ]
            )
    arm = "情景 版本 方案 每小时 最低年度 最弱年度路径 最差回撤 最差日 最差三十日 交易成本 资金费净支出 平均持仓 平均成交数 未成交 最高持仓权益比 超权益小时 路径"
    out = dict(
        [
            save("annual", header, years),
            save("monthly", LABEL + " 月 每小时", months),
            save(
                "controls",
                "年 递补 情景 对照 路径 共同约束通过 增量 行情变化 成本影响 资金费影响 退出影响 回撤变化 最差日变化 相同分钟用量超过限制 超过单资产限制 平均抵消名义额",
                controls,
            ),
            save(
                "estimates",
                "情景 试验 参照 净增量 改善年 递补增量 最高年度回撤增加 全期回撤变化 下限 上限 通过",
                summary,
            ),
            save("totals", arm, totals),
            save("failures", "年 递补 情景 起点 延迟 版本 方案 问题", failures),
        ]
    )
    accepted = not failures and len(verdict) == 2 and all(verdict)
    frozen(
        HOME / "conclusion.json",
        dict(
            plan=SOURCE_PLAN,
            code=digest(Path(__file__)),
            references=refs,
            outputs=out,
            failed=len(failures),
            passed=accepted,
        ),
    )
    print(len(years), len(controls), len(failures), accepted)
    print([[r[0], r[1], r[2], round(r[3], 5), round(r[6], 3)] for r in summary if r[2] in (8, 7, 6)])


if __name__ == "__main__":
    main()
