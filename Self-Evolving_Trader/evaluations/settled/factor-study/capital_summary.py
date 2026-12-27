import pandas as pd, numpy as np
from pathlib import Path

p = Path("evaluations/settled/factor-study/iteration/classification")
for k in ("continuity", "independent"):
    a = pd.read_csv(p / ("capital-" + k + ".csv"))
    print(k, len(a), a["耗尽 UTC"].notna().sum())
    reference = pd.read_csv(p / ("price-" + k + ".csv")).rename(columns={"条件": "场景", "版本": "迭代"})
    idx = ["账户", "场景", "迭代"]
    orig = a[a.规模约束 == "原策略"].set_index(idx).sort_index()
    b = reference.set_index(idx).sort_index()
    assert orig.index.equals(b.index)
    np.testing.assert_allclose(orig.每小时净收益, b.每小时净收益, atol=1.0e-7, rtol=0)
    if k == "continuity":
        rows = a[(a.账户 == "original.hour-v1") & (a.场景 == "增加成本") & (a.迭代 == "统一改动")]
        print(rows.iloc[:, [3, 5, 6, 7, 10, 15, 16, 17, 18, 20]].round(4).to_string(index=False))
    for label in a.规模约束.unique():
        if label == "原策略":
            continue
        x = a[a.规模约束 == label].set_index(idx).sort_index()
        normal = x.xs("正常", level=1)
        print(
            label,
            "max",
            round(x.最大事前敞口比.max(), 4),
            round(x.按开盘净值最大敞口比.max(), 4),
            "better",
            sum(x.增量 > 1.0e-6),
            "worse",
            sum(x.增量 < -1.0e-6),
            "risk",
            sum(x["回撤%"] < orig["回撤%"] - 1.0e-6),
            "return",
            round(normal.每小时净收益.mean(), 5),
            "base",
            round(normal.对照每小时.mean(), 5),
        )
    if k == "independent":
        print(
            a[(a.迭代 == "对照") & (a.场景 == "正常")]
            .pivot(index="账户", columns="规模约束", values="每小时净收益")
            .round(4)
            .to_string()
        )
