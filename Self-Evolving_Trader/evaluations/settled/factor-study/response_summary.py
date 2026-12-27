from pathlib import Path
import pandas as pd, numpy as np
from sim.regime_report import block_range

p = Path("evaluations/settled/factor-study/iteration/weekday")
d = pd.read_csv(p / "conditional-breadth.csv")
m = d.groupby(["条件", "方式"])
keys = ["月", "相位", "情景"]
ref = m.get_group(("原策略", "原规则")).set_index(keys).sort_index()
cases = pd.read_csv(p / "risks.csv")
base = (
    cases[(cases.筛选 == "共同记录") & (cases.规则 == "保留首次调仓")]
    .rename(columns={"月份": "月", "启动": "相位", "条件": "情景"})
    .set_index(keys)
    .sort_index()
)
np.testing.assert_allclose(base.收益, ref.净收益, atol=1.0e-6, rtol=0)
out = []
for (strategy, rule), item in m:
    q = item.set_index(keys).sort_index()
    for tag, a, b in [
        ("三年", "2024-01", "2027-01"),
        ("前两年", "2024-01", "2026-01"),
        ("本年", "2026-01", "2027-01"),
        ("2023", "2023-01", "2024-01"),
        ("近85天", "2026-10", "2027-01"),
    ]:
        flag = (ref.index.get_level_values(0) >= a) & (ref.index.get_level_values(0) < b)
        control = ref[flag]
        model = q[flag]
        x = control.xs("常规", level=2)
        y = model.xs("常规", level=2)
        diff = model.净收益 - control.净收益
        rates = diff.groupby(level=2).sum() / control.小时.groupby(level=2).sum()
        inc = y.净收益 - x.净收益
        g = inc.groupby(level=0).mean()
        hours = y.小时.sum()
        lower, upper = block_range(g.values, y.小时.groupby(level=0).mean().values, 5000, 2785)
        out.append(
            [
                strategy,
                rule,
                tag,
                x.净收益.sum() / hours,
                y.净收益.sum() / hours,
                rates["常规"],
                rates["加成本"],
                rates["延迟信号"],
                (inc.groupby(level=1).sum() > 1.0e-6).sum(),
                (g > 1.0e-6).sum(),
                lower,
                upper,
                x.回撤.max() * 100,
                y.回撤.max() * 100,
                y.回撤.quantile(0.95) * 100,
                (x.费用 - y.费用).sum() / hours,
                (y.负收益 - x.负收益).sum() / hours,
                (x.正收益 - y.正收益).sum() / hours,
                y.生效数.mean(),
            ]
        )
s = pd.DataFrame(
    out,
    columns=[
        "触发",
        "操作",
        "区间",
        "原规则",
        "每小时",
        "增量",
        "高成本增量",
        "晚信号增量",
        "改善起点",
        "改善月",
        "下界",
        "上界",
        "原回撤",
        "新回撤",
        "回撤95",
        "省费用",
        "减亏",
        "错失",
        "生效次数",
    ],
)
s.to_csv(p / "conditional-summary.csv", index=False, encoding="utf-8-sig")
f = s[s.区间 == "三年"]
print(f.nlargest(5, "增量").iloc[:, :15].round(4).to_string(index=False))
print(f.nsmallest(3, "新回撤").iloc[:, :15].round(4).to_string(index=False))
