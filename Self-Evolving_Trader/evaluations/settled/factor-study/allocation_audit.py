from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from family_report import ROOT, CASES, matches
from rebalance_report import bootstrap

KEY = "901dbbafc35912a7862c00802d08f533e3634a8298acf714c463d144c0411f50"
PLAN = ROOT / "allocation-components.json"
DIR = ROOT / "allocation-components"
PREV = ROOT / "allocation-timing"
CODE = ROOT.parents[1]
ARMS = read(PLAN)["design"]["versions"]
TYPES = ("regular", "pressure")
FEATURES = ["方向贡献", "选币贡献", "仓位贡献", "成本影响", "资金费影响", "退出准备影响"]
STEPS = ["启动", "延迟"]
COMPARE = [(1, 0), (3, 2), (1, 3), (2, 0), (5, 0), (5, 4), (1, 5)]


def load(year, omit, tier, source):
    part = f"{tier}-{year}-{omit}"
    folder = DIR / part
    old = PREV / part
    file = folder / "validated.json"
    assert digest(file) == source["received"][part]
    journal = read(file)
    assert journal["proof"] == KEY == digest(PLAN) and journal["code"] == digest(
        CODE / "allocation_components.py"
    )
    assert journal["previous"] == digest(old / "receipt.json")
    assert all(digest(folder / name) == v for name, v in journal["files"].items())
    assert all(digest(old / name) == v for name, v in read(old / "receipt.json")["tables"].items())
    data = pd.read_csv(folder / "weights.csv")
    missed = pd.read_csv(folder / "missing.csv")
    inputs = pd.read_csv(folder / "plans.csv")
    checks = pd.read_csv(folder / "controls.csv")
    n = 18 if tier == "regular" else 12
    assert (
        journal["paths"] == len(data)
        and len(missed) == journal["missing"]
        and len(data) + len(missed) == n * 6
    )
    assert len(checks) == 1 and checks.最大指标差.max() < 1.0e-6 and checks.最大逐时差.max() < 1.0e-6
    assert not data.duplicated(STEPS + ["版本"]).any() and not inputs.duplicated(["时间", "启动"]).any()
    matches((data.版本 < 2).astype(int), data.复用)
    matches(np.minimum(inputs.原多, inputs.新多), inputs.共同多)
    matches(np.minimum(inputs.原空, inputs.新空), inputs.共同空)
    matches(inputs.时间 - inputs.行情截止, 3600)
    for s in ("原", "新", "共同"):
        assert ((inputs[s + "多"] + inputs[s + "空"]) <= 7350.000001).all()
    with np.load(folder / "income.npz", allow_pickle=False) as f:
        net = f["net"]
    assert len(data) == len(net) and (data.总小时 == net.shape[1]).all() and np.isfinite(net).all()
    matches(net.mean(1), data.每小时)
    matches(net.sum(1), data.净收益)
    matches(net.std(axis=1, ddof=1), data.小时标准差)
    matches(net.min(1), data.最差小时)
    matches(net.reshape(len(data), -1, 24).sum(2).min(1), data.最差日)
    matches(data[FEATURES].sum(1), data.每小时)
    nav = 10000.0 + np.column_stack((np.zeros(len(data)), net.cumsum(1)))
    matches(100 * (1 - nav / np.maximum.accumulate(nav, axis=1)).max(1), data.最大回撤)
    with np.load(old / "ledgers.npz", allow_pickle=False) as f:
        comparison = f["net"]
    previous = pd.read_csv(old / "scores.csv")
    for x, z in ((0, 0), (1, 2)):
        a = data[data.版本 == x].sort_values(STEPS)
        b = previous[previous.版本 == z].sort_values(STEPS)
        assert np.array_equal(a[STEPS].values, b[STEPS].values)
        matches(net[a.index], comparison[b.index])
        matches(a.交易成本, b.交易成本)
        matches(a.成交数, b.成交数)
    return data, net, inputs, missed


def analyze(year, omit, tier, source):
    p, net, inputs, missing = load(year, omit, tier, source)
    if len(missing):
        return {}, [], [], [], missing.values.tolist()
    n = net.shape[1]
    frames = {}
    parts = []
    annual = []
    branches = []
    for k, label in enumerate(ARMS):
        group = p[p.版本 == k].sort_values(STEPS)
        frames[k] = net[group.index].mean(0)
        annual.append(
            [
                year,
                omit,
                tier,
                k,
                label,
                len(group),
                n,
                group.每小时.mean(),
                group.每小时.min(),
                group.最大回撤.max(),
                group.最差日.min(),
                group.最差小时.min(),
                group.平均持仓.mean(),
                group.平均净敞口绝对值.mean(),
                group.交易成本.mean() / n,
                group.资金费净支出.mean() / n,
                group.总成交额.mean() / n,
                group.小时标准差.mean(),
                group.未成交.sum(),
                group.部分.sum(),
            ]
        )
    for x, z in COMPARE:
        a = p[p.版本 == x].sort_values(STEPS)
        b = p[p.版本 == z].sort_values(STEPS)
        assert np.array_equal(a[STEPS].values, b[STEPS].values)
        actual = net[a.index] - net[b.index]
        gain = actual.mean()
        risk = a.最大回撤.max() - b.最大回撤.max()
        outcomes = a[FEATURES].mean() - b[FEATURES].mean()
        matches(outcomes.sum(), gain)
        parts.append(
            [
                year,
                omit,
                tier,
                x,
                z,
                n,
                gain,
                int((actual.sum(1) > 1.0e-6).sum()),
                len(a),
                risk,
                a.最差日.min() - b.最差日.min(),
                a.平均持仓.mean() - b.平均持仓.mean(),
                a.平均净敞口绝对值.mean() - b.平均净敞口绝对值.mean(),
                *outcomes.values,
            ]
        )
    gross = frames[1] - frames[0]
    common = frames[3] - frames[2]
    variation = frames[1] - frames[3]
    original = frames[2] - frames[0]
    matches(gross, common + variation + original)
    for label in ("原", "新", "共同"):
        buy = inputs[label + "多"]
        sell = inputs[label + "空"]
        branches.append(
            [
                year,
                omit,
                tier,
                label,
                n,
                len(buy),
                buy.mean(),
                sell.mean(),
                abs(buy - sell).mean(),
                gross.mean(),
                common.mean(),
                variation.mean(),
                original.mean(),
            ]
        )
    return frames, annual, parts, branches, []


def save(name, title, values):
    def rounded(x):
        if isinstance(x, (float, np.floating)):
            assert math.isfinite(x)
            return round(float(x), 9) or 0.0
        return x

    f = DIR / (name + ".csv")
    columns = title.split()
    assert all(len(r) == len(columns) for r in values)
    write(f, columns, [[rounded(x) for x in row] for row in values])
    return f.name, digest(f)


def main():
    source = read(DIR / "evidence.json")
    assert (
        source["plan"] == KEY
        and len(source["received"]) == 12
        and source["end"] > source["begin"] > source["issued_ms"]
    )
    assert source["files"] == digest(DIR / "timing.csv")
    clock = pd.read_csv(DIR / "timing.csv")
    assert len(clock) == 30 and clock.路径.sum() == source["profiles"]
    details = []
    changes = []
    examples = []
    issues = []
    results = {}
    for y, o in [*CASES, (2022, 0)]:
        for tier in TYPES:
            key = y, o, tier
            frame, annual, paired, sizing, errors = analyze(*key, source)
            results[key] = frame
            details.extend(annual)
            changes.extend(paired)
            examples.extend(sizing)
            issues.extend(errors)
    profile = "年 递补 情景 编号 方案 路径 小时 每小时 最差路径 最大回撤 最差日 最差小时 平均持仓 平均净额绝对值 每小时成本 每小时资金费 每小时成交额 小时标准差 未成交 部分成交"
    columns = (
        "年 递补 情景 版本 对照 小时 每小时增量 改善路径 路径 回撤变化 最差日变化 持仓变化 净额绝对值变化 "
        + " ".join(FEATURES)
    )
    partitions = "年 递补 情景 方案 小时 有效时点 计划多头均值 计划空头均值 计划净额绝对值 全部增量 配平后增量 新方案规模影响 原方案规模影响"
    outputs = {
        "yearly": (profile, details),
        "contrasts": (columns, changes),
        "decomposed": (partitions, examples),
        "failed": ("年 递补 费用 启动 延迟 编号 原因", issues),
    }
    totals = []
    effects = []
    status = []
    if not issues:
        measures = pd.DataFrame(details, columns=profile.split())
        pairs = pd.DataFrame(changes, columns=columns.split())
        for tier in TYPES:

            def main_study(d):
                return d[(d.年 >= 2023) & (d.递补 == 0) & (d.情景 == tier)]

            scores = main_study(measures)
            compare = main_study(pairs)
            for k, label in enumerate(ARMS):
                items = scores[scores.编号 == k]
                assert len(items) == 4 and items.小时.sum() == 34896

                def w(f):
                    return np.average(items[f], weights=items.小时)

                totals.append(
                    [
                        tier,
                        k,
                        label,
                        w("每小时"),
                        items.最大回撤.max(),
                        items.最差日.min(),
                        items.最差小时.min(),
                        w("平均持仓"),
                        w("平均净额绝对值"),
                        w("每小时成本"),
                        w("每小时资金费"),
                        w("每小时成交额"),
                        w("小时标准差"),
                        items.最差路径.min(),
                    ]
                )
            raw = []
            for year in range(2023, 2027):
                matrix = results[year, 0, tier]
                moves = np.vstack([matrix[0] * 0] + [matrix[x] - matrix[z] for x, z in COMPARE])
                raw.append(moves.reshape(len(moves), -1, 24).sum(2))
            for (x, z), ci in zip(COMPARE, bootstrap(raw, 28)[1:], strict=True):
                qualified = compare[(compare.版本 == x) & (compare.对照 == z)]

                def avg(f):
                    return np.average(qualified[f], weights=qualified.小时)

                a = scores[scores.编号 == x]
                b = scores[scores.编号 == z]
                gain = avg("每小时增量")
                matches(gain, ci[0])
                tail = a.最大回撤.max() - b.最大回撤.max()
                daily = a.最差日.min() - b.最差日.min()

                def relative(y, o):
                    return (results[y, o, tier][x] - results[y, o, tier][z]).mean()

                swap = relative(2026, 1)
                count = int((qualified.每小时增量 > 1e-8).sum())
                effects.append(
                    [
                        tier,
                        x,
                        z,
                        gain,
                        count,
                        tail,
                        daily,
                        swap,
                        relative(2022, 0),
                        *ci[1:],
                        qualified.改善路径.sum(),
                        qualified.路径.sum(),
                        avg("持仓变化"),
                        avg("净额绝对值变化"),
                        *[avg(k) for k in FEATURES],
                    ]
                )
                if (x, z) == (3, 2):
                    status.append(
                        [
                            tier,
                            x,
                            z,
                            int(gain > 1.0e-8 and count >= 3 and swap > 1.0e-8 and tail <= 1.0000001),
                        ]
                    )
    outputs["summary"] = (
        "情景 编号 方案 每小时 最大回撤 最差日 最差小时 平均持仓 平均净额绝对值 每小时成本 每小时资金费 每小时成交额 小时标准差 最差路径",
        totals,
    )
    outputs["increment"] = (
        "情景 版本 对照 每小时增量 改善年 最大回撤变化 最差日变化 递补增量 压力年增量 区块下界 区块上界 多重比较下界 改善路径 路径数 实际持仓差 实际净额绝对值差 "
        + " ".join(FEATURES),
        effects,
    )
    outputs["criteria"] = ("情景 版本 对照 满足", status)
    files = dict(save(k, *v) for k, v in outputs.items())
    kept = not issues and len(status) == 2 and all(row[-1] for row in status)
    frozen(
        DIR / "analysis.json",
        dict(
            spec=KEY,
            source=digest(Path(__file__)),
            input=digest(DIR / "evidence.json"),
            keep=kept,
            fail=len(issues),
            files=files,
            method="每条资金路径分别按实际成交复算。在调仓时的已知价格上控制多空目标，执行后的名义差异按实际持仓列报。配平后的差异包含成交费用及残余敞口。",
        ),
    )
    print(len(details), len(issues), kept)
    print([r[:9] for r in effects if (r[1], r[2]) in ((1, 0), (3, 2), (5, 0))])


if __name__ == "__main__":
    main()
