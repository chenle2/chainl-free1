from pathlib import Path
import pandas as pd, numpy as np
from sim.regime_report import block_range

root = Path("evaluations/settled/factor-study/iteration/classification")
d = pd.read_csv(root / "deferral.csv")
assert (d.耗尽 < 0).all()
p = d.groupby(["账户", "门槛", "延迟"])
out = []
for (name, kind, lag), data in p:
    if kind == "对照":
        continue
    axes = ["月", "情景"]
    a = p.get_group((name, "对照", 0)).set_index(axes).sort_index()
    b = data.set_index(axes).sort_index()
    assert a.index.equals(b.index)
    effects = b.净收益 - a.净收益
    diff = effects.groupby(level=1).sum() / a.时长.groupby(level=1).sum()
    base, after = a.xs("常规", level=1), b.xs("常规", level=1)
    gain = effects.xs("常规", level=1)
    total = base.时长.sum()
    early = gain.index < "2026-01"
    prior = gain[early].sum() / base[early].时长.sum()
    future = gain[~early].sum() / base[~early].时长.sum()
    lo, hi = block_range(gain.to_numpy(), base.时长.to_numpy(), 4000, 981)
    fee = (base.费用 - after.费用).sum() / total
    fund = (base.资金费 - after.资金费).sum() / total
    out.append(
        [
            name,
            kind,
            lag,
            base.净收益.sum() / total,
            after.净收益.sum() / total,
            diff["常规"],
            diff["加成本"],
            diff["延迟信号"],
            lo,
            hi,
            prior,
            future,
            int((gain > 1.0e-6).sum()),
            fee,
            fund,
            diff["常规"] - fee - fund,
            after.符合条件.sum(),
            int(after.笔数.sum() - base.笔数.sum()),
            base.回撤.max() * 100,
            after.回撤.max() * 100,
        ]
    )
s = pd.DataFrame(
    out,
    columns=[
        "账户",
        "条件",
        "推迟小时",
        "原每小时",
        "新每小时",
        "增量",
        "高成本增量",
        "滞后增量",
        "配对下界",
        "配对上界",
        "设计增量",
        "年内增量",
        "改善月数",
        "费用节省",
        "资金费节省",
        "价格变化贡献",
        "触发次数",
        "成交数变化",
        "原最大月内回撤%",
        "现最大月内回撤%",
    ],
)
s.to_csv(root / "deferral-summary.csv", encoding="utf-8-sig", index=False)
match = s[(s.配对下界 > 0) & (s.高成本增量 > 0) & (s.滞后增量 > 0) & (s.设计增量 > 0) & (s.年内增量 > 0)]
print("matched", len(match), match.账户.nunique())
print(match.nlargest(4, "增量").iloc[:, :12].round(4).to_string(index=False))
for label, q in s[s.推迟小时 == 1].groupby("条件"):
    print(
        label,
        (q.增量 > 1.0e-8).sum(),
        round(q.增量.median(), 3),
        round(q.费用节省.median(), 3),
        round(q.年内增量.median(), 3),
    )
print(
    s[s.账户.str.startswith("confirmation.confirm-adaptive")]
    .nlargest(3, "增量")
    .iloc[:, 1:12]
    .round(4)
    .to_string(index=False)
)
