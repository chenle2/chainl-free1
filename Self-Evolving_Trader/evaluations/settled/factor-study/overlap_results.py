from pathlib import Path
import numpy as np, pandas as pd
from sim.regime_report import block_range

p = Path("evaluations/settled/factor-study/iteration/classification")
c = pd.read_csv(p / "overlap.csv")
d = pd.read_csv(p / "dispatch.csv")
ids = ["月份", "启动小时", "情景"]
reference = (
    d[(d.规则 == "混合估计并限制轮换") & (d.预测时长 == 6) & (d.调仓间隔 == 6)]
    .rename(columns={"场景": "情景"})
    .set_index(ids)
    .sort_index()
)
matches = c[(c.策略排序 == "混合") & (c.重叠惩罚 == 0) & (c.仓位约束 == "等分")].set_index(ids).sort_index()
assert np.array_equal(reference.index, matches.index)
np.testing.assert_allclose(matches.净收益, reference.净收益, rtol=0, atol=1.0e-6)
assert (c.净值耗尽 < 0).all()
rows = []
for (method, pressure, policy), item in c.groupby(["策略排序", "重叠惩罚", "仓位约束"]):
    base = c[(c.策略排序 == method) & (c.重叠惩罚 == 0) & (c.仓位约束 == "等分")].set_index(ids).sort_index()
    study = item.set_index(ids).sort_index()
    assert base.index.equals(study.index)
    for period, start, end in [
        ("设计", "2024-01", "2026-01"),
        ("年内", "2026-01", "2027-01"),
        ("全程", "2024-01", "2027-01"),
        ("近期", "2026-10", "2027-01"),
    ]:
        dates = base.index.get_level_values(0)
        mask = (dates >= start) & (dates < end)
        before = base[mask]
        after = study[mask]
        origin = before.xs("正常", level=2)
        test = after.xs("正常", level=2)
        edge = after.净收益 - before.净收益
        changes = edge.groupby(level=2).sum() / after.时长.groupby(level=2).sum()
        net = edge.xs("正常", level=2)
        phase = net.groupby(level=1).sum() / test.时长.groupby(level=1).sum()
        gain = net.groupby(level=0).mean()
        lower, upper = block_range(gain.to_numpy(), test.时长.groupby(level=0).mean().to_numpy(), 4000, 19485)
        h = test.时长.sum()
        rows.append(
            [
                method,
                pressure,
                policy,
                period,
                origin.净收益.sum() / h,
                test.净收益.sum() / h,
                changes["正常"],
                changes["成本提高"],
                changes["信息滞后"],
                lower,
                upper,
                (gain > 1.0e-8).sum(),
                len(gain),
                (phase > 1.0e-8).sum(),
                test.最大回撤.max() * 100,
                origin.最大回撤.max() * 100,
                test.平均重叠.mean(),
                test.最大单币占比均值.mean(),
                test.替换次数.mean(),
                (origin.费用.sum() - test.费用.sum()) / h,
                (origin.资金费.sum() - test.资金费.sum()) / h,
                (test.亏损合计.sum() - origin.亏损合计.sum()) / h,
                (origin.盈利合计.sum() - test.盈利合计.sum()) / h,
            ]
        )
df = pd.DataFrame(
    rows,
    columns=[
        "方法",
        "惩罚",
        "仓位",
        "期间",
        "对照",
        "候选",
        "增量",
        "成本升高增量",
        "信息滞后增量",
        "下界",
        "上界",
        "改善月数",
        "总月数",
        "改善启动数",
        "回撤",
        "原回撤",
        "平均重叠",
        "最大单币占比",
        "月均替换次数",
        "费用节省",
        "资金费节省",
        "减亏",
        "错失收益",
    ],
)
df.to_csv(p / "overlap-summary.csv", encoding="utf-8-sig", index=False)
for name, part in df[df.期间 == "全程"].groupby("方法"):
    print(
        name,
        part.nlargest(2, "候选").iloc[:, [1, 2, 5, 6, 7, 8, 9, 10, 13, 14, 16, 18]].round(4).values.tolist(),
    )
print(
    df[(df.方法 == "混合") & (df.仓位 == "等分")]
    .iloc[:, [1, 3, 5, 6, 16, 18, 19, 21, 22]]
    .round(4)
    .to_string(index=False)
)
