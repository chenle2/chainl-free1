from pathlib import Path
import pandas as pd, numpy as np
from sim.regime_report import block_range

p = Path("evaluations/settled/factor-study/iteration/weekday")
d = pd.read_csv(p / "conflict.csv")
original = pd.read_csv(p / "trade-summary.csv")
items = d.groupby("方法")
index = ["月", "相位", "情景"]
base = items.get_group("仅动量与资金费").set_index(index).sort_index()
early = items.get_group("持仓相对全体").set_index(index).sort_index()
result = []
for regime, values in items:
    trial = values.set_index(index).sort_index()
    assert base.index.equals(trial.index)
    for period, begin, end in (
        ("先行年份", "2023-01", "2024-01"),
        ("三年", "2024-01", "2027-01"),
        ("设计", "2024-01", "2026-01"),
        ("本年", "2026-01", "2027-01"),
        ("近85天", "2026-10", "2027-01"),
        ("排除十二月", "2024-01", "2026-12"),
    ):
        month = base.index.get_level_values(0)
        selected = (month >= begin) & (month < end)
        a = base[selected]
        b = trial[selected]
        r = early[selected]
        m = a.xs("常规", level=2)
        n = b.xs("常规", level=2)
        v = r.xs("常规", level=2)
        hours = m.小时.sum()
        gain = (b.收益 - a.收益).groupby(level=2).sum() / a.小时.groupby(level=2).sum()
        delta = n.收益 - m.收益
        daily = n.两个事件日 - m.两个事件日
        shift = delta.groupby(level=1).sum()
        cohort = delta.groupby(level=0).mean()
        lo, hi = block_range(cohort.values, m.小时.groupby(level=0).mean().values, 4000, 619)
        result.append(
            [
                regime,
                period,
                m.收益.sum() / hours,
                v.收益.sum() / hours,
                n.收益.sum() / hours,
                gain["常规"],
                gain["加成本"],
                gain["延迟信号"],
                lo,
                hi,
                (shift > 1.0e-7).sum(),
                (cohort > 1.0e-7).sum(),
                (delta - daily).sum() / hours,
                daily.sum() / 48,
                (m.费用 - n.费用).sum() / hours,
                (m.资金费 - n.资金费).sum() / hours,
                n.回撤.max() * 100.0,
                n.回撤.quantile(0.95) * 100.0,
                int(n.不同调仓次数.sum()),
            ]
        )
s = pd.DataFrame(
    result,
    columns=[
        "方案",
        "阶段",
        "基础每小时",
        "原附加因素",
        "新规则",
        "相对基础",
        "费用压力",
        "滞后",
        "下界",
        "上界",
        "获益起点",
        "获益月份",
        "两日贡献归零后增量",
        "两日累计贡献",
        "费用节省",
        "资金费节省",
        "最大回撤",
        "95回撤",
        "改动次数",
    ],
)
s.to_csv(p / "conflict-results.csv", encoding="utf-8-sig", index=False)
for period in ("三年", "本年", "近85天", "设计"):
    source = s[s.阶段 == period]
    print(period, source.nlargest(3, "新规则").iloc[:, [0, 4, 5, 8, 9, 12, 13, 16]].round(3).values.tolist())
show = s.pivot(index="方案", columns="阶段", values="相对基础")
print(show[["三年", "设计", "本年", "近85天", "排除十二月"]].round(4).to_string())
