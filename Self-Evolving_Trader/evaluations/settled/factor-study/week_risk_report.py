from pathlib import Path
import pandas as pd, numpy as np
from sim.regime_report import block_range

p = Path("evaluations/settled/factor-study/iteration/weekday")
a = pd.read_csv(p / "risks.csv")
rows = []
for (mode, rule), g in a.groupby(["筛选", "规则"]):
    idx = ["月份", "启动", "条件"]
    ref = a[(a.规则 == "原调仓") & (a.筛选 == mode)].set_index(idx).sort_index()
    v = g.set_index(idx).sort_index()
    assert v.index.equals(ref.index)
    for label, start, stop in [
        ("其他年", "2023-01", "2024-01"),
        ("全程", "2024-01", "2027-01"),
        ("近85天", "2026-10", "2027-01"),
        ("设计", "2024-01", "2026-01"),
        ("本年", "2026-01", "2027-01"),
    ]:
        t = v.index.get_level_values(0)
        select = (t >= start) & (t < stop)
        old = ref[select]
        update = v[select]
        x = old.xs("常规", level=2)
        y = update.xs("常规", level=2)
        z = update.收益 - old.收益
        returns = z.groupby(level=2).sum() / old.小时.groupby(level=2).sum()
        delta = z.xs("常规", level=2)
        duration = y.小时
        h = duration.sum()
        months = delta.groupby(level=0).mean()
        starts = delta.groupby(level=1).sum() / duration.groupby(level=1).sum()
        lo, hi = block_range(months.values, duration.groupby(level=0).mean().values, 5000, 288421)
        rows.append(
            [
                mode,
                rule,
                label,
                x.收益.sum() / h,
                y.收益.sum() / h,
                returns["常规"],
                returns["加成本"],
                returns["延迟信号"],
                lo,
                hi,
                int((months > 0).sum()),
                len(months),
                int((starts > 0).sum()),
                starts.min(),
                starts.max(),
                100 * x.回撤.max(),
                100 * y.回撤.max(),
                100 * y.回撤.mean(),
                100 * y.回撤.quantile(0.95),
                (x.费用 - y.费用).sum() / h,
                (x.资金费 - y.资金费).sum() / h,
                (y.负收益 - x.负收益).sum() / h,
                (x.正收益 - y.正收益).sum() / h,
            ]
        )
s = pd.DataFrame(
    rows,
    columns=[
        "来源",
        "方案",
        "窗口",
        "对照",
        "每小时",
        "增量",
        "高成本",
        "滞后",
        "下界",
        "上界",
        "改善月",
        "月数",
        "改善起点",
        "最小增量",
        "最大增量",
        "原最大回撤%",
        "新最大回撤%",
        "平均回撤%",
        "回撤95%",
        "费用节省",
        "资金费节省",
        "损失减少",
        "失去盈利",
    ],
)
s.to_csv(p / "methods.csv", index=False, encoding="utf-8-sig")
print(
    s[(s.窗口 == "全程") & (s.来源 == "自身记录")]
    .sort_values("增量", ascending=False)
    .iloc[:, [1, 4, 5, 6, 7, 8, 12, 16, 18]]
    .round(4)
    .to_string(index=False)
)
print(
    s[(s.窗口 == "全程") & (s.来源 == "共同记录")]
    .nlargest(4, "每小时")
    .iloc[:, [1, 4, 5, 8, 12, 16, 18]]
    .round(4)
    .to_string(index=False)
)
