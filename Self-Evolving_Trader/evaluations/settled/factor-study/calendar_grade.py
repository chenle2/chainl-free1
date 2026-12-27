from pathlib import Path
import numpy as np, pandas as pd
from sim.regime_report import block_range

p = Path("evaluations/settled/factor-study/iteration/classification")
d = pd.read_csv(p / "calendar-forecast.csv")
rows = []
for k, v in d.groupby(["账户", "评估因素", "情景"]):
    w = v.预测偏弱小时
    hi = v.预测偏强小时
    diff = v.偏强时段净额 / hi - v.偏弱时段净额 / w
    all_rate = v.总净额.sum() / v.全部小时.sum()
    low, up = block_range((diff * v.全部小时).to_numpy(), v.全部小时.to_numpy(), 5000, 6521)
    rows.append(
        [
            *k,
            len(v),
            all_rate,
            v.偏弱时段净额.sum() / w.sum(),
            v.偏强时段净额.sum() / hi.sum(),
            (diff * v.全部小时).sum() / v.全部小时.sum(),
            (diff > 0).sum(),
            low,
            up,
            v.偏弱组亏损小时.sum() / w.sum(),
            v.偏强组亏损小时.sum() / hi.sum(),
        ]
    )
s = pd.DataFrame(
    rows,
    columns=[
        "账户",
        "时段",
        "情景",
        "月数",
        "原均值",
        "弱组",
        "强组",
        "差额",
        "强组领先月份",
        "下界",
        "上界",
        "弱组亏损比例",
        "强组亏损比例",
    ],
)
s.to_csv(p / "calendar-tests.csv", index=False, encoding="utf-8-sig")
for method, x in s[s.情景 == "常规"].groupby("时段"):
    print(
        method,
        len(x),
        int((x.差额 > 0).sum()),
        int((x.下界 > 0).sum()),
        int((x.上界 < 0).sum()),
        round(float(x.差额.median()), 4),
    )
    print(x.nlargest(1, "差额").iloc[0, :11].tolist())
print(s[(s.情景 == "常规") & (s.账户 == "aligned.ridge-short")].round(3).to_string(index=False))
