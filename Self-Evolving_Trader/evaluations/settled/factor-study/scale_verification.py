from __future__ import annotations
import math
from pathlib import Path
import pandas as pd
import numpy as np
from sim.live_table import write
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from family_review import ROOT, SOURCE, CASES, validated, matches

HOME = ROOT / "capacity-check"
APPROVED = "535194621406937e3a8fbd941093b4e810e8e47a495a2543b2ae1bcb9b0fa70d"
GROUPS = ("relative-ratio-buffer", "regime-half")
SPLITS = {"regular": (0, 60, 180), "pressure": (180, 600)}
BASIC = "情景 起点 延迟 策略 本金 上限 年 剔除LAB 跨年".split()
LONG = "起始年 年数 期初资产 期末资产 有效小时 净收益 每小时 最大回撤 回撤金额 最长未恢复小时 期末未恢复小时 最长连续亏损日 最差日 最差小时 最差滚动三十日 最差5%日平均 正收益日数 总天数 正收益年数 最低年度净收益 最低净值 超过本金比例 持仓额 平均净持仓 成交数 交易成本 资金费支出 交易总额 目标笔数 小额受限 增量受限 受限率 目标金额偏离率 净持仓偏离率 最高持仓权益比 高于权益小时 未成交 部分".split()


def streak(mask):
    misplaced = np.flatnonzero(~np.asarray(mask, dtype=bool))
    boundaries = np.r_[-1, misplaced, len(mask)]
    return int(np.diff(boundaries).max() - 1), int(len(mask) - 1 - boundaries[-2])


def horizon(rows, series):
    capital = float(rows.期初净值.iloc[0])
    assert len(series) == int(rows.小时.sum()) and capital > 0 and np.isfinite(series).all()
    nav = capital + np.r_[0.0, series.cumsum()]
    assert abs(nav[-1] - rows.期末净值.iloc[-1]) < 1.0e-5 and nav.min() > 0
    high = np.maximum.accumulate(nav)
    gap = high - nav
    draw = 100 * (gap / high).max()
    underwater, closing = streak(gap[1:] > 1.0e-7)
    loss = series.reshape(-1, 24).sum(1)
    tail = np.sort(loss)[: int(math.ceil(len(loss) * 0.05))]
    rolling = nav[720:] - nav[:-720]

    def total(k):
        return float(rows[k].sum())

    def mean(k):
        return float(np.average(rows[k], weights=rows.小时))

    short = total("最小量或金额受限")
    count = total("预期持仓笔")
    full = total("实际目标金额")
    metrics = [
        int(rows.年.iloc[0]),
        len(rows),
        capital,
        nav[-1],
        len(series),
        series.sum(),
        series.mean(),
        draw,
        gap.max(),
        underwater,
        closing,
        streak(loss < -1.0e-8)[0],
        loss.min(),
        series.min(),
        rolling.min(),
        tail.mean(),
        int((loss > 1.0e-8).sum()),
        len(loss),
        int((rows.净收益 > 0).sum()),
        rows.净收益.min(),
        nav.min(),
        100 * float((nav[1:] > capital).mean()),
        mean("平均持仓"),
        mean("平均净持仓"),
        int(total("成交数")),
        total("交易成本"),
        total("资金费支出"),
        total("交易总额"),
        int(count),
        int(short),
        int(total("增量不足次数")),
        100 * short / max(1.0, count),
        100 * total("最终绝对偏离") / max(1.0, full),
        100 * total("最终净额偏离") / max(1.0, full),
        rows.最高持仓权益比.max(),
        int(total("高于权益小时")),
        int(total("未成交")),
        int(total("部分")),
    ]
    assert len(metrics) == len(LONG)
    return metrics


def audit(tier, lag):
    name = f"{tier}-{lag}"
    source = HOME / name
    j = source / "summary.json"
    proof = read(j)
    assert proof["design"] == APPROVED and proof["program"] == digest(SOURCE / "scale_report.py")
    assert proof["execution"] == digest(SOURCE / "allocation_scale.py") and all(
        digest(source / k) == v for k, v in proof["data"].items()
    )
    a = pd.read_csv(source / "accounts.csv")
    c = pd.read_csv(source / "histories.csv")
    errors = pd.read_csv(source / "exceptions.csv")
    controls = pd.read_csv(source / "verified.csv")
    assert len(a) == proof["paths"] and len(errors) == proof["errors"]
    assert not a.duplicated(BASIC).any() and (a.情景 == tier).all() and (a.延迟 == lag).all()
    assert len(c) == 12 * len(a) and not c.duplicated(BASIC + ["月份"]).any()
    assert (
        len(controls) == 60
        and controls.逐时最大差.abs().max() < 1.0e-6
        and controls.交易成本差.abs().max() < 1.0e-6
    )
    for col in (
        "小时",
        "净收益",
        "成交数",
        "交易成本",
        "预期持仓笔",
        "最小量或金额受限",
        "增量不足次数",
        "最终绝对偏离",
        "实际目标金额",
    ):
        matches(c.groupby(BASIC)[col].sum().reindex(a.set_index(BASIC).index), a[col])
    with np.load(source / "hours.npz", allow_pickle=False) as z:
        pnl, offset = z["values"], z["offsets"]
        assert (
            offset[0] == 0 and offset[-1] == len(pnl) and np.array_equal(np.diff(offset), a.小时.to_numpy())
        )
    duration = {y: (8784 if y == 2024 else 8592 if y == 2026 else 8760) for y, o in CASES}
    assert (a.小时 == a.年.map(duration)).all()

    def curve(i):
        return pnl[offset[i] : offset[i + 1]]

    assert len(a[a.跨年 == 0]) + len(errors[errors.跨年 == 0]) == 540
    for i, r in a.iterrows():
        v = curve(i)
        assert abs(v.sum() - r.净收益) < 1.0e-6 and abs(r.每小时 - v.mean()) < 1.0e-8
        assert abs(v.reshape(-1, 24).sum(1).min() - r.最差日) < 1.0e-6
        assert abs(r.期初净值 + r.净收益 - r.期末净值) < 1.0e-5
        if not r.跨年 or r.年 == 2023:
            assert r.期初净值 == r.本金
        nav = np.r_[0.0, v.cumsum()] + r.期初净值
        assert abs(100 * (1 - nav / np.maximum.accumulate(nav)).max() - r.最大回撤) < 1.0e-7
    seen = 0
    for y, o in CASES:
        for mode in (tier, "direct"):
            reference, _, old, missed, source_sha = validated(y, o, mode)
            assert missed.empty
            picked = reference[
                (reference.费用 == tier)
                & (reference.延迟秒 == lag)
                & (reference.复投 == 0)
                & (reference.启动 < 6)
                & (reference.策略.isin(GROUPS))
            ]
            for i, oldrow in picked.iterrows():
                target = a.index[
                    (a.策略 == oldrow.策略)
                    & (a.起点 == oldrow.启动)
                    & (a.年 == y)
                    & (a.剔除LAB == o)
                    & (a.上限 == 10000)
                    & (a.跨年 == 0)
                ]
                assert len(target) == 1
                matches(curve(target[0]), old[i])
                assert abs(a.交易成本[target[0]] - oldrow.综合交易成本) < 1.0e-6
                seen += 1
    assert seen == 60
    exact = []
    for vals, group in a.groupby(BASIC[:6] + ["跨年", "剔除LAB"]):
        if vals[-2] and len(group) != 4:
            continue
        current = group.sort_values("年")
        sub = [current] if vals[-2] else [current.loc[[i]] for i in current.index]
        for one in sub:
            if vals[-2]:
                assert tuple(one.年) == (2023, 2024, 2025, 2026)
                matches(one.期末净值.to_numpy()[:-1], one.期初净值.to_numpy()[1:])
            net = np.concatenate([curve(i) for i in one.index])
            result = horizon(one, net)
            exact.append([*vals, *result])
    return exact, errors.values.tolist(), digest(j), len(a)


def stats(all_rows):
    summary = []
    years = []
    for (tier, uid, fund, limit), group in all_rows.groupby(["情景", "策略", "本金", "上限"]):
        desired = 6 * len(SPLITS[tier])
        ordinary = group[(group.跨年 == 0) & (group.剔除LAB == 0)]
        rolling = group[(group.跨年 == 1) & (group.剔除LAB == 0)]
        reduced = group[group.剔除LAB == 1]
        key = [tier, uid, fund, limit]
        if len(ordinary) != 4 * desired or len(rolling) != desired or len(reduced) != desired:
            continue
        if not (rolling.有效小时 == 34896).all():
            raise ValueError("跨年小时数不足")
        annual = ordinary.groupby("起始年").每小时.mean()
        rate = np.average(ordinary.每小时, weights=ordinary.有效小时)
        cumulative = rolling.每小时.mean()
        low = rolling.每小时.min()
        unit = all_rows[
            (all_rows.情景 == tier) & (all_rows.策略 == uid) & (all_rows.上限 == 10000) & (all_rows.跨年 == 1)
        ]
        expect = unit.每小时.mean() * limit / 10000
        out = [
            *key,
            rate * 1.0,
            int((annual > 0).sum()),
            annual.min(),
            ordinary.最大回撤.max(),
            reduced.每小时.mean(),
            reduced.最大回撤.max(),
            cumulative,
            low,
            rolling.每小时.max(),
            expect,
            cumulative - expect,
            rolling.最大回撤.mean(),
            rolling.最大回撤.max(),
            rolling.回撤金额.max(),
            rolling.最长未恢复小时.max(),
            rolling.期末未恢复小时.max(),
            rolling.最长连续亏损日.max(),
            rolling.最差日.min(),
            rolling.最差小时.min(),
            rolling.最差滚动三十日.min(),
            rolling["最差5%日平均"].min(),
            rolling.持仓额.mean(),
            rolling.成交数.mean(),
            rolling.交易成本.mean() / 34896,
            rolling.资金费支出.mean() / 34896,
            rolling.受限率.mean(),
            rolling.目标金额偏离率.mean(),
            rolling.净持仓偏离率.mean(),
            rolling.最高持仓权益比.max(),
            rolling.高于权益小时.max(),
            rolling.部分.sum(),
            rolling.未成交.sum(),
        ]
        summary.append(out)
        for y, o in CASES:
            sel = group[(group.跨年 == 0) & (group.剔除LAB == o) & (group.起始年 == y)]
            assert len(sel) == desired
            years.append(
                [
                    *key,
                    y,
                    o,
                    len(sel),
                    sel.每小时.mean(),
                    sel.每小时.min(),
                    int((sel.每小时 > 0).sum()),
                    sel.最大回撤.max(),
                    sel.最差日.min(),
                    sel.最差滚动三十日.min(),
                    sel.受限率.mean(),
                    sel.目标金额偏离率.mean(),
                    sel.最高持仓权益比.max(),
                ]
            )
    return summary, years


def table(name, headers, rows):
    path = HOME / (name + ".csv")

    def clean(x):
        if isinstance(x, (np.integer, int)):
            return int(x)
        if not isinstance(x, (np.floating, float)):
            return x
        if not math.isfinite(x):
            raise ValueError("汇总数值无效")
        v = round(float(x), 7)
        return v if v else 0.0

    assert all(len(row) == len(headers) for row in rows), (name, len(headers), len(rows[0]))
    write(path, headers, [[clean(v) for v in row] for row in rows])
    return path.name, digest(path)


def main():
    assert digest(ROOT / "capacity-check.json") == APPROVED
    sources = {}
    runs = []
    errors = []
    verified = 0
    for tier, delays in SPLITS.items():
        for lag in delays:
            data, missing, v, seen = audit(tier, lag)
            sources[tier + "-" + str(lag)] = v
            runs.extend(data)
            errors.extend(missing)
            verified += seen
    labels = [*BASIC[:6], "跨年", "剔除LAB", *LONG]
    df = pd.DataFrame(runs, columns=labels)
    assert not df.duplicated([*BASIC[:6], "跨年", "剔除LAB", "起始年"]).any()
    summary, annual = stats(df)
    metrics = "情景 策略 本金 上限 按年重置每小时 年度均值盈利数 最低年度均值 最差年度回撤 递补每小时 递补最差回撤 连续每小时 最低路径 最高路径 线性折算 偏离线性 连续平均回撤 连续最差回撤 连续回撤额 最长未恢复小时 最长期末未恢复小时 最长连续亏损日 最差日 最差小时 最差三十日 最差5%日平均 平均持仓 平均成交数 交易成本每小时 资金费每小时 受限率 目标金额偏离率 净持仓偏离率 最高持仓权益比 高于权益小时 部分 未成交"
    year_header = "情景 策略 本金 上限 年 剔除LAB 路径 每小时 最差路径 盈利路径数 最差回撤 最差日 最差连续三十日 受限率 目标金额偏离率 最高持仓权益比"
    files = dict(
        [
            table("paths", labels, runs),
            table("failures", BASIC + ["原因"], errors),
            table("summary", metrics.split(), summary),
            table("annual", year_header.split(), annual),
        ]
    )
    if not errors:
        assert len(summary) == 36 and verified == 4860 and len(runs) == 3240
    frozen(
        HOME / "manifest.json",
        dict(
            proof=APPROVED,
            code=digest(Path(__file__)),
            files=files,
            sources=sources,
            rows=verified,
            missing=len(errors),
        ),
    )
    print("核对", verified, len(runs), len(summary), len(errors))
    for line in summary:
        if line[0] == "pressure" and line[2] == 10000 and line[3] in (10000, 2500, 500):
            print(line[1], line[3], *[round(line[k], 4) for k in (4, 10, 11, 16, 21, 29)])


if __name__ == "__main__":
    main()
