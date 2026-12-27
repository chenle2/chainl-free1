from pathlib import Path
import pandas as pd, numpy as np

p = Path("evaluations/settled/factor-study/iteration/weekday")
a = pd.read_csv(p / "rank-coins.csv")
q = pd.read_csv(p / "rank-days.csv")
e = pd.read_csv(p / "rank-events.csv")
r = pd.read_csv(p / "trade-summary.csv")
rows = []
for label, prior in (("总体", "2024-01"), ("年内", "2026-01"), ("近85天", "2026-10")):
    for item in ("大户相对全体", "流动性支持"):
        subset = a[(a.月份 >= prior) & (a.因素 == item)]
        daily = q[(q.月份 >= prior) & (q.因素 == item)]
        days = daily.groupby("日期UTC").增量.mean()
        hour = len(days) * 24
        by_currency = subset.groupby("合约").总影响.sum() / 48
        record = r[
            (r.调仓 == "弱日不换仓")
            & (r.特征 == item)
            & (r.时段 == label)
            & (r.幅度 == (0.25 if item == "大户相对全体" else 0.5))
        ].iloc[0]
        assert (
            abs(by_currency.sum() - days.sum()) < 1.0e-6
            and abs(record.差额 - by_currency.sum() / hour) < 1.0e-7
        )
        selected = e[(e.月份 >= prior) & (e.因素 == item)]
        for key, total in by_currency.items():
            credit = subset[subset.合约 == key]
            rows.append(
                [
                    label,
                    item,
                    key,
                    hour,
                    total,
                    total / hour,
                    credit.价格增量.sum() / 48,
                    credit.资金费节省.sum() / 48,
                    credit.交易成本节省.sum() / 48,
                ]
            )
        print(
            label,
            item,
            round(record.差额, 4),
            len(selected),
            round(float((selected.总增量 > 0.0).mean()), 3),
            by_currency.nsmallest(3).round(2).to_dict(),
            by_currency.nlargest(3).round(2).to_dict(),
        )
        if label == "近85天" and item == "大户相对全体":
            print("days", days.nsmallest(3).round(2).to_dict())
            print(selected.nsmallest(3, "总增量").iloc[:, [1, 3, 5, 6, 7]].round(2).values.tolist())
pd.DataFrame(
    rows,
    columns=[
        "范围",
        "因素",
        "合约",
        "小时",
        "平均净变化",
        "每小时变化",
        "价格增量",
        "资金费节省",
        "交易成本节省",
    ],
).to_csv(p / "feature-legs.csv", index=False, encoding="utf-8-sig")
