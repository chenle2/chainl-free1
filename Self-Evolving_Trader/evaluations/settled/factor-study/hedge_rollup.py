from pathlib import Path
import pandas as pd, numpy as np
from sim.regime_report import block_range

p = Path("evaluations/settled/factor-study/iteration/classification")
d = pd.read_csv(p / "market-hedges.csv")
assert len(d) == 108864 and (d.耗尽时间 < 0).all()
idx = ["月份", "启动", "情景"]
out = []
groups = d.groupby(["账户", "模型", "调整比例"])
for (name, strategy, pct), table in groups:
    control = groups.get_group((name, "保持原组合", 0.0)).set_index(idx).sort_index()
    trial = table.set_index(idx).sort_index()
    assert trial.index.equals(control.index)
    for period, start, stop in (
        ("全程", "2024-01", "2027-01"),
        ("前两年", "2024-01", "2026-01"),
        ("年内", "2026-01", "2027-01"),
        ("近85天", "2026-10", "2027-01"),
    ):
        sel = (trial.index.get_level_values(0) >= start) & (trial.index.get_level_values(0) < stop)
        case = trial[sel]
        old = control[sel]
        change = case.净收益 - old.净收益
        effect = change.groupby(level=2).sum() / case.时长.groupby(level=2).sum()
        reference = old.xs("正常", level=2)
        fitted = case.xs("正常", level=2)
        diff = change.xs("正常", level=2)
        phase = diff.groupby(level=1).sum() / fitted.时长.groupby(level=1).sum()
        month = diff.groupby(level=0).mean()
        hours = fitted.时长.groupby(level=0).mean()
        lo, hi = block_range(month.to_numpy(), hours.to_numpy(), 5000, 72045)
        h = fitted.时长.sum()
        q = lambda x: (reference[x] - fitted[x]).sum() / h
        gain = effect["正常"]
        out.append(
            [
                name,
                strategy,
                pct,
                period,
                reference.净收益.sum() / h,
                fitted.净收益.sum() / h,
                gain,
                effect["压力"],
                effect["滞后"],
                lo,
                hi,
                (phase > 1.0e-8).sum(),
                phase.min(),
                (month > 1.0e-7).sum(),
                len(month),
                gain - q("费用") - q("资金费"),
                q("费用"),
                q("资金费"),
                reference.最大回撤.max() * 100.0,
                fitted.最大回撤.max() * 100.0,
                fitted.市场敏感度.mean(),
                fitted.净仓位比例.mean(),
                -q("亏损合计"),
                q("盈利合计"),
            ]
        )
df = pd.DataFrame(
    out,
    columns=[
        "账户",
        "模型",
        "调整比例",
        "范围",
        "对照",
        "新每小时",
        "增量",
        "成本升高增量",
        "滞后增量",
        "下界",
        "上界",
        "获益起点",
        "最差起点增量",
        "改善月数",
        "总月数",
        "价差收益增量",
        "费用节省",
        "资金费节省",
        "对照回撤%",
        "改动回撤%",
        "市场敏感度",
        "净敞口",
        "减亏",
        "错失收益",
    ],
)
df.to_csv(p / "hedge-summary.csv", encoding="utf-8-sig", index=False)
for name, rows in df.groupby("账户"):
    key = rows[rows.范围 == "前两年"].nlargest(1, "新每小时").iloc[0]
    hold = rows[(rows.范围 == "年内") & (rows.模型 == key.模型) & (rows.调整比例 == key.调整比例)].iloc[0]
    all_rows = rows[rows.范围 == "全程"]
    best = all_rows.nlargest(1, "新每小时").iloc[0]
    print(
        name,
        key.模型,
        key.调整比例,
        round(key.增量, 4),
        round(hold.增量, 4),
        best.模型,
        best.调整比例,
        [round(x, 4) for x in [best.对照, best.新每小时, best.下界, best.上界, best["改动回撤%"]]],
    )
print("robust", len(df[(df.范围 == "全程") & (df.下界 > 0) & (df.成本升高增量 > 0) & (df.滞后增量 > 0)]))
