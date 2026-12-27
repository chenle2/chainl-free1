import pandas as pd, numpy as np
from pathlib import Path
from sim.regime_report import block_range

p = Path("evaluations/settled/factor-study/iteration/classification")
d = pd.read_csv(p / "guard.csv")
ref = pd.read_csv(p / "dispatch.csv")
path = d[(d["方案"] == "保持动量")].sort_values(["月份", "启动小时", "场景"])
q = ref[(ref["规则"] == "动量入选复核") & (ref["预测时长"] == 6) & (ref["调仓间隔"] == 6)].sort_values(
    ["月份", "启动小时", "场景"]
)
assert np.allclose(path["净收益"], q["净收益"], rtol=0, atol=1.0e-6)
rows = []
for period, start, end in [
    ("设计", "2024-01", "2026-01"),
    ("年内", "2026-01", "2027-01"),
    ("全程", "2024-01", "2027-01"),
    ("近期", "2026-10", "2027-01"),
]:
    src = d[(d["月份"] >= start) & (d["月份"] < end)].sort_values(["场景", "月份", "启动小时"])
    base = src[src["方案"] == "保持动量"].set_index(["场景", "月份", "启动小时"])
    for name, part in src.groupby("方案"):
        v = part.set_index(["场景", "月份", "启动小时"])
        assert (v.index == base.index).all()
        combined = v["净收益"] - base["净收益"]
        conditions = combined.groupby(level=0).sum() / v["时长"].groupby(level=0).sum()
        normal = v.loc["正常"]
        a = base.loc["正常"]
        diff = combined.loc["正常"]
        hours = normal.时长.sum()
        average = normal.净收益.sum() / hours
        phase = diff.groupby(level=1).sum() / normal["时长"].groupby(level=1).sum()
        m = diff.groupby(level=0).mean()
        span = normal["时长"].groupby(level=0).mean()
        low, high = block_range(m.values, span.values, 4000, 2337)
        rows.append(
            [
                name,
                period,
                float(average),
                conditions["正常"],
                conditions["成本提高"],
                conditions["信息滞后"],
                low,
                high,
                (m > 0).sum(),
                len(m),
                (phase > 0).sum(),
                normal.最大回撤.max() * 100,
                a.最大回撤.max() * 100,
                (a.费用.sum() - normal.费用.sum()) / hours,
                (a.资金费.sum() - normal.资金费.sum()) / hours,
                normal.决策偏离率.mean(),
            ]
        )
summary = pd.DataFrame(
    rows,
    columns=[
        "方案",
        "阶段",
        "每小时",
        "增量",
        "高成本增量",
        "晚信息增量",
        "下界",
        "上界",
        "改善月数",
        "总月数",
        "改善启动数",
        "最差月内回撤",
        "基准最差月内回撤",
        "省费用",
        "省资金费",
        "偏离率",
    ],
)
summary.to_csv(p / "guard-summary.csv", index=False, encoding="utf-8-sig")
for key, g in summary.groupby("阶段"):
    print(key, int((g["增量"] > 1.0e-8).sum()), int((g["下界"] > 0).sum()))
    print(g.nlargest(2, "增量").iloc[:, [0, 2, 3, 4, 5, 6, 7, 8, 10, 11, 15]].round(4).values.tolist())
print(summary[summary.方案 == "固定四分之一岭回归"].iloc[:, [1, 2, 3, 6, 7]].round(4).values.tolist())
