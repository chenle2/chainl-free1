import pandas as pd, numpy as np
from pathlib import Path
from sim.regime_report import block_range

root = Path("evaluations/settled/factor-study/iteration/classification")
src = pd.read_csv(root / "calendar-executions.csv")
raw = src.groupby(["账户", "条件", "动作", "剩余比例"])
out = []
for (uid, rule, action, scale), part in raw:
    if rule == "对照":
        continue
    idx = ["月份", "情景"]
    line = part.set_index(idx).sort_index()
    control = raw.get_group((uid, "对照", "原计划", 1.0)).set_index(idx).sort_index()
    assert line.index.equals(control.index)
    old = control.xs("常规", level=1)
    case = line.xs("常规", level=1)
    effect = line.净收益 - control.净收益
    gain = effect.groupby(level=1).sum() / line.时长.groupby(level=1).sum()
    x = effect.xs("常规", level=1)
    earlier = x[x.index < "2026-01"]
    recent = x[x.index >= "2026-01"]
    first = float(earlier.sum() / case.loc[earlier.index].时长.sum()) if len(earlier) else None
    later = float(recent.sum() / case.loc[recent.index].时长.sum())
    lo, hi = block_range(x.values, case.时长.values, 5000, 83920)
    denom = old.时长.sum()
    fee = (old.费用 - case.费用).sum() / denom
    interest = (old.资金费 - case.资金费).sum() / denom
    price = gain["常规"] - fee - interest
    out.append(
        [
            uid,
            rule,
            action,
            scale,
            old.净收益.sum() / denom,
            case.净收益.sum() / denom,
            gain["常规"],
            gain["成本上调"],
            gain["信息滞后"],
            first,
            later,
            lo,
            hi,
            len(case),
            (x > 1.0e-7).sum(),
            fee,
            interest,
            price,
            100 * old.回撤.max(),
            100 * case.回撤.max(),
            int((line.耗尽 >= 0).sum()),
            case.成交数.sum() - old.成交数.sum(),
        ]
    )
summary = pd.DataFrame(
    out,
    columns=[
        "账户",
        "条件",
        "动作",
        "目标比例",
        "原每小时",
        "新每小时",
        "增量",
        "提高成本",
        "信号滞后",
        "2024至2025",
        "2026",
        "下界",
        "上界",
        "月份",
        "获益月数",
        "节省费用",
        "节省资金费",
        "价格增量",
        "原最大月内回撤%",
        "新最大月内回撤%",
        "耗尽",
        "成交增量",
    ],
)
summary.to_csv(root / "calendar-earnings.csv", encoding="utf-8-sig", index=False)
for (rule, action), g in summary[summary.目标比例 == 0.0].groupby(["条件", "动作"]):
    print(
        rule,
        action,
        int((g.增量 > 1.0e-7).sum()),
        int((g.下界 > 0).sum()),
        *(round(v, 3) for v in [g.增量.median(), g.节省费用.median(), g.价格增量.median()]),
    )
valid = summary[
    (summary.下界 > 0)
    & (summary.提高成本 > 0)
    & (summary.信号滞后 > 0)
    & (summary["2024至2025"] > 0)
    & (summary["2026"] > 0)
    & (summary.新每小时 > 0)
]
print("candidates", len(valid))
print(valid.nlargest(4, "增量").iloc[:, :12].round(4).to_string(index=False))
pressure = summary[summary.账户.str.startswith("confirmation.confirm-adaptive")].nlargest(3, "增量")
print(pressure.iloc[:, 1:12].round(4).to_string(index=False))
