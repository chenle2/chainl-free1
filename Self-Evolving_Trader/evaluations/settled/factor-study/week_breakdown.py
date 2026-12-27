from pathlib import Path
import numpy as np, pandas as pd

p = Path("evaluations/settled/factor-study/iteration/weekday")
g = pd.read_csv(p / "calendar.csv")
h = g[(g.情景 == "常规") & (g.月份 >= "2024-01")]
controls = h[h.方法 == "按期调仓"].set_index(["月份", "相位"]).sort_index()
rows = []
for name in ("按期调仓", "共同弱日", "避开本起点弱日", "固定星期5"):
    q = h[h.方法 == name].set_index(["月份", "相位"]).sort_index()
    index = q.回撤.idxmax()
    deltas = q.净收益 - controls.净收益
    increase = q.回撤 - controls.回撤
    m = deltas.groupby("月份").mean()
    print(
        name,
        index,
        *[
            round(float(a), 3)
            for a in [
                q.loc[index].回撤,
                controls.loc[index].回撤,
                q.loc[index].净收益,
                controls.loc[index].净收益,
            ]
        ],
        "max rise",
        increase.idxmax(),
        round(increase.max(), 3),
    )
    if name in ("共同弱日", "避开本起点弱日"):
        print("months", m.nsmallest(4).round(2).to_dict(), m.nlargest(4).round(2).to_dict())
        print(
            "after",
            round((m.sum() - m.nlargest(3).sum()) / q.小时.groupby("月份").mean().sum(), 4),
            int((increase > 0.02).sum()),
            int((increase < -0.02).sum()),
        )
    for month, r in q.groupby(level="月份"):
        base = controls.loc[month]
        changes = deltas.loc[month]
        rows.append(
            [
                month,
                name,
                r.小时.mean(),
                base.净收益.mean(),
                r.净收益.mean(),
                changes.mean(),
                (changes > 0).sum(),
                base.回撤.mean() * 100,
                r.回撤.mean() * 100,
                r.回撤.max() * 100,
                changes.min(),
                changes.max(),
                r.跳过次数.mean(),
            ]
        )
pd.DataFrame(
    rows,
    columns=[
        "月份",
        "规则",
        "小时数",
        "原平均",
        "新平均",
        "变化",
        "改善起点",
        "原平均回撤%",
        "新平均回撤%",
        "新最差回撤%",
        "起点最低差",
        "起点最高差",
        "平均跳过次数",
    ],
).to_csv(p / "effects-monthly.csv", index=False, encoding="utf-8-sig")
