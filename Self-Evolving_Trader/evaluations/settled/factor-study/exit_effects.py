from pathlib import Path
import numpy as np
import pandas as pd
from sim.regime_report import block_range

p = Path("evaluations/settled/factor-study/iteration/classification")
data = pd.read_csv(p / "guard-phase.csv")
assert len(data) == 100440 and (data["失败时点"] < 0).all()
grouped = data.groupby(["账户", "条件", "恢复"])
numbers = []
for (uid, key, rec), group in grouped:
    source = grouped.get_group((uid, "原策略", "原计划")).set_index(["月份", "启动时点", "场景"]).sort_index()
    part = group.set_index(["月份", "启动时点", "场景"]).sort_index()
    assert (part.index == source.index).all()
    for period, start, stop in (
        ("设计", "2024-01", "2026-01"),
        ("年内", "2026-01", "2027-01"),
        ("最近", "2026-10", "2027-01"),
        ("全程", "2024-01", "2027-01"),
    ):
        dates = part.index.get_level_values(0)
        mask = (dates >= start) & (dates < stop)
        earlier = source[mask]
        recent = part[mask]
        delta = recent.收益 - earlier.收益
        per = delta.groupby(level=2).sum() / recent.时长.groupby(level=2).sum()
        gain = delta.xs("正常", level=2)
        model = recent.xs("正常", level=2)
        base = earlier.xs("正常", level=2)
        hour = model.时长
        total = hour.sum()
        paired = gain.groupby(level=0).mean()
        phase = gain.groupby(level=1).sum() / hour.groupby(level=1).sum()
        lower, upper = block_range(paired.to_numpy(), hour.groupby(level=0).mean().to_numpy(), 4000, 827)
        cost = (base.费用.sum() - model.费用.sum()) / total
        fund = (base.资金费.sum() - model.资金费.sum()) / total
        extra = (model.检查次数 - base.检查次数).mean()
        price = per["正常"] - cost - fund
        numbers.append(
            [
                uid,
                key,
                rec,
                period,
                base.收益.sum() / total,
                model.收益.sum() / total,
                per["正常"],
                per["成本升高"],
                per["信号晚一小时"],
                (paired > 1.0e-7).sum(),
                len(paired),
                (phase > 1.0e-7).sum(),
                phase.min(),
                phase.max(),
                lower,
                upper,
                price,
                cost,
                fund,
                base.回撤.max() * 100,
                model.回撤.max() * 100,
                extra,
            ]
        )
columns = [
    "账户",
    "条件",
    "恢复",
    "窗口",
    "对照",
    "候选",
    "增量",
    "高成本",
    "信息滞后",
    "改善月数",
    "总月数",
    "改善启动数",
    "启动最低",
    "启动最高",
    "下界",
    "上界",
    "价格贡献",
    "费用节省",
    "资金费节省",
    "对照回撤",
    "改动回撤",
    "月均额外调仓时点",
]
table = pd.DataFrame(numbers, columns=columns)
table.to_csv(p / "exits-review.csv", encoding="utf-8-sig", index=False)
all_months = table[table.窗口 == "全程"]
quality = (all_months.增量 > 0) & (all_months.高成本 > 0) & (all_months.信息滞后 > 0)
print("all", sum(quality), sum(quality & (all_months.下界 > 0)))
for name, scope in all_months.groupby("账户"):
    best = scope.nlargest(1, "增量").iloc[0]
    learning = table[(table.账户 == name) & (table.窗口 == "设计")].nlargest(1, "增量").iloc[0]
    hold = table[
        (table.账户 == name)
        & (table.条件 == learning.条件)
        & (table.恢复 == learning.恢复)
        & (table.窗口 == "年内")
    ].iloc[0]
    print(
        name,
        best[
            ["条件", "恢复", "对照", "候选", "下界", "上界", "改善启动数", "改善月数", "价格贡献", "费用节省"]
        ]
        .map(lambda z: round(float(z), 4) if not isinstance(z, str) else z)
        .tolist(),
    )
    print("earlier", learning.条件, learning.恢复, round(learning.增量, 4), "year", round(hold.增量, 4))
