from pathlib import Path
import pandas as pd

p = Path("evaluations/settled/factor-study/iteration/weekday")
q = pd.read_csv(p / "continuous.csv")
out = []
for capital, portion in q.groupby("本金"):
    for condition, h in portion.groupby("情景"):
        control = h[h.策略 == "原调仓"].set_index("相位").sort_index()
        for (origin, model), part in h.groupby(["依据", "策略"]):
            model_values = part.set_index("相位").sort_index()
            v = model_values.每小时净收益
            delta = v - control.每小时净收益
            out.append(
                [
                    capital,
                    condition,
                    origin,
                    model,
                    v.mean(),
                    v.median(),
                    v.min(),
                    v.max(),
                    delta.mean(),
                    int((delta > 1.0e-8).sum()),
                    model_values.最大回撤.median(),
                    model_values.最大回撤.max(),
                    (v > 0).sum(),
                    model_values.最差不利估值.min(),
                    (control.费用 - model_values.费用).mean(),
                    (control.资金费 - model_values.资金费).mean(),
                ]
            )
d = pd.DataFrame(
    out,
    columns=[
        "本金",
        "条件",
        "方法",
        "处理方式",
        "每小时均值",
        "每小时中位",
        "最差每小时",
        "最好每小时",
        "平均提升",
        "改善起点",
        "回撤中位",
        "最高回撤",
        "盈利起点",
        "不利估值",
        "费用节省",
        "资金费节省",
    ],
)
d.to_csv(p / "continuous-summary.csv", index=False, encoding="utf-8-sig")
print(
    d[d.条件 == "常规"]
    .sort_values(["本金", "每小时均值"], ascending=False)
    .iloc[:, [0, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12]]
    .round(3)
    .to_string(index=False)
)
