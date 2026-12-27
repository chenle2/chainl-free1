from pathlib import Path
import numpy as np, pandas as pd
from sim.regime_report import block_range

root = Path("evaluations/settled/factor-study/iteration")
d = pd.read_csv(root / "weekday/calendar.csv")
ref = pd.read_csv(root / "classification/deferral.csv")
axis = ["月份", "相位", "情景"]
good = (
    d[(d.相位 == 17) & (d.方法 == "避开本起点弱日") & (d.月份 >= "2024-01")]
    .set_index(["月份", "情景"])
    .sort_index()
)
check = (
    ref[(ref.账户 == "original.rate") & (ref.门槛 == "按星期弱时段") & (ref.延迟 == -1)]
    .rename(columns={"月": "月份"})
    .set_index(["月份", "情景"])
    .sort_index()
)
assert check.index.equals(good.index)
np.testing.assert_allclose(check.净收益, good.净收益, atol=1.0e-7, rtol=0.0)
out = []
for tag, section in d.groupby("方法"):
    master = d[d.方法 == "按期调仓"].set_index(axis).sort_index()
    trial = section.set_index(axis).sort_index()
    assert trial.index.equals(master.index)
    for name, first, last in (
        ("2023", "2023-01", "2024-01"),
        ("总体", "2024-01", "2027-01"),
        ("设计", "2024-01", "2026-01"),
        ("年内", "2026-01", "2027-01"),
        ("近期", "2026-10", "2027-01"),
        ("四年", "2023-01", "2027-01"),
    ):
        month = master.index.get_level_values(0)
        take = (month >= first) & (month < last)
        old = master[take]
        new = trial[take]
        base = old.xs("常规", level=2)
        cur = new.xs("常规", level=2)
        total = cur.小时.sum()
        paired = new.净收益 - old.净收益
        rate = paired.groupby(level=2).sum() / new.小时.groupby(level=2).sum()
        change = paired.xs("常规", level=2)
        score = change.groupby(level=1).sum() / cur.小时.groupby(level=1).sum()
        by_month = change.groupby(level=0).mean()
        low, high = block_range(by_month.values, cur.小时.groupby(level=0).mean().values, 5000, 237)
        fee = (base.费用 - cur.费用).sum() / total
        carry = (base.资金费 - cur.资金费).sum() / total
        out.append(
            [
                tag,
                name,
                base.净收益.sum() / total,
                cur.净收益.sum() / total,
                rate["常规"],
                rate["加成本"],
                rate["延迟信号"],
                (score > 1.0e-7).sum(),
                score.min(),
                score.max(),
                score[17],
                int((score > score[17] + 1.0e-8).sum()) + 1,
                (by_month > 1.0e-7).sum(),
                len(by_month),
                low,
                high,
                fee,
                carry,
                rate["常规"] - fee - carry,
                base.回撤.max() * 100,
                cur.回撤.max() * 100,
                cur.跳过次数.mean(),
            ]
        )
summary = pd.DataFrame(
    out,
    columns=[
        "方法",
        "区间",
        "原平均",
        "新平均",
        "差额",
        "费用压力",
        "信号延迟",
        "获益起点",
        "最差变化",
        "最佳变化",
        "17时增量",
        "17时增量名次",
        "获益月份",
        "总月份",
        "区间下界",
        "区间上界",
        "费用节省",
        "资金费节省",
        "毛收益贡献",
        "原回撤",
        "新回撤",
        "月平均跳过次数",
    ],
)
summary.to_csv(root / "weekday/summary.csv", index=False, encoding="utf-8-sig")
print(summary[summary.方法 == "避开本起点弱日"].round(4).to_string(index=False))
q = summary[summary.区间 == "总体"]
print(q.nlargest(6, "新平均").iloc[:, [0, 3, 4, 5, 6, 7, 14, 15]].round(4).to_string(index=False))
