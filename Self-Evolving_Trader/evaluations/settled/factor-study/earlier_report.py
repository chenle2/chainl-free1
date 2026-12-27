from pathlib import Path
import pandas as pd, numpy as np
from sim.regime_report import block_range

p = Path("evaluations/settled/factor-study/iteration/classification")
d = pd.read_csv(p / "legacy-update.csv")
x = d.groupby(["账户", "改动选择"])
rows = []
for (name, method), data in x:
    old = x.get_group((name, "原规则")).set_index(["场景", "模拟开始 UTC"])
    new = data.set_index(["场景", "模拟开始 UTC"])
    assert old.index.equals(new.index)
    delta = new.收益 - old.收益
    effect = delta.groupby(level=0).sum() / new.时长.groupby(level=0).sum()
    base = old.loc["正常"]
    test = new.loc["正常"]
    a = delta.loc["正常"]
    h = test.时长.sum()
    lo, hi = block_range(a.values, test.时长.values, 6000, 628)
    rows.append(
        [
            name,
            method,
            base.收益.sum() / h,
            test.收益.sum() / h,
            effect["正常"],
            effect["成本升高"],
            effect["信息滞后"],
            lo,
            hi,
            int((a > 1.0e-7).sum()),
            test.回撤.max() * 100,
            base.回撤.max() * 100,
            base.成交笔数.sum(),
            test.成交笔数.sum(),
        ]
    )
summary = pd.DataFrame(
    rows,
    columns=[
        "账户",
        "选择方法",
        "基准",
        "候选",
        "改善",
        "高成本改善",
        "滞后改善",
        "配对下界",
        "配对上界",
        "获益月数",
        "新回撤",
        "原回撤",
        "原成交数",
        "新成交数",
    ],
)
summary.to_csv(p / "legacy-effect.csv", index=False, encoding="utf-8-sig")
print(summary[summary.账户 == "original.hour-v7"].round(4).to_string(index=False))
print(
    summary[(summary.配对下界 > 0) & (summary.高成本改善 > 0) & (summary.滞后改善 > 0)]
    .iloc[:, :5]
    .round(4)
    .to_string(index=False)
)
print(
    d[(d.账户 == "original.hour-v7") & (d.场景 == "正常") & (d.改动选择 == "扣除误差后选择")]
    .iloc[:, 4]
    .tolist()
)
