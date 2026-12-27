from pathlib import Path
import numpy as np, pandas as pd
from sim.regime_report import block_range

p = Path("evaluations/settled/factor-study/iteration/weekday")
l = pd.read_csv(p / "ratio-continuous.csv")
z = pd.read_csv(p / "ratio-monthly.csv")
control = pd.read_csv(p / "continuous.csv")
for new, old, method in (("按期", "本起点", "原调仓"), ("弱日不换仓", "全起点", "保留首次调仓")):
    index = ["本金", "相位", "情景"]
    a = l[(l.依据 == new) & (l.策略 == "仅动量与资金费")].set_index(index).sort_index()
    b = control[(control.依据 == old) & (control.策略 == method)].set_index(index).sort_index()
    assert a.index.equals(b.index)
    np.testing.assert_allclose(a.期末净值, b.期末净值, atol=1.0e-6, rtol=0)
rows = []
for (allocation, mode, name, tier), records in l.groupby(["本金", "依据", "策略", "情景"]):
    selection = (l.本金 == allocation) & (l.依据 == mode) & (l.情景 == tier) & (l.策略 == "仅动量与资金费")
    prior = l[selection].set_index("相位").sort_index()
    candidate = records.set_index("相位").sort_index()
    diff = candidate.每小时净收益 - prior.每小时净收益
    monthly = z[(z.本金 == allocation) & (z.依据 == mode) & (z.情景 == tier)]
    history = (
        monthly[monthly.策略 == name].groupby("月份").净变化.mean()
        - monthly[monthly.策略 == "仅动量与资金费"].groupby("月份").净变化.mean()
    )
    days = np.array(
        [24 * pd.Timestamp(tag + "-01").days_in_month if tag != "2026-12" else 576 for tag in history.index]
    )
    np.testing.assert_allclose(history.sum() / days.sum(), diff.mean(), atol=1.0e-6)
    lower, upper = block_range(history.values, days, 5000, 48777)
    rate = candidate.每小时净收益
    rows.append(
        [
            allocation,
            mode,
            name,
            tier,
            prior.每小时净收益.mean(),
            rate.mean(),
            rate.median(),
            diff.mean(),
            (diff > 1.0e-7).sum(),
            rate.min(),
            rate.max(),
            candidate.最大回撤.max(),
            candidate.最大回撤.median(),
            lower,
            upper,
            (history > 1.0e-7).sum(),
            int(candidate["净值耗尽 UTC"].notna().sum()),
            (candidate.最大回撤 < prior.最大回撤).sum(),
        ]
    )
df = pd.DataFrame(
    rows,
    columns=[
        "本金",
        "调仓",
        "方法",
        "环境",
        "对照",
        "平均",
        "中位",
        "增量",
        "获益启动数",
        "最差",
        "最好",
        "最差回撤",
        "中位回撤",
        "下界",
        "上界",
        "获益月数",
        "耗尽数",
        "回撤下降相位",
    ],
)
df.to_csv(p / "ratio-summary.csv", index=False, encoding="utf-8-sig")
print(
    df[(df.本金 == "固定上限") & (df.调仓 == "弱日不换仓") & (df.环境 == "常规")]
    .iloc[:, [2, 4, 5, 7, 8, 9, 11, 12, 13, 14, 15]]
    .round(4)
    .to_string(index=False)
)
print(
    df[(df.方法 == "方向冲突停用") & (df.调仓 == "弱日不换仓")]
    .iloc[:, [0, 3, 5, 7, 8, 9, 11, 16]]
    .round(4)
    .to_string(index=False)
)
