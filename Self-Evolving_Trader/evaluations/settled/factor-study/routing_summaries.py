import pandas as pd, numpy as np
from pathlib import Path

p = Path("evaluations/settled/factor-study/iteration/classification")
d = pd.read_csv(p / "dispatch.csv")
assert len(d) == 23328 and d["净值耗尽"].max() < 0


def stats(q):
    norm = q[q["场景"] == "正常"]
    prof = lambda table: table["净收益"].sum() / table["时长"].sum()
    earned = prof(norm)
    fees = norm["费用"].sum() / norm["时长"].sum()
    l = np.array([prof(x) for _, x in norm.groupby("启动小时")])
    s = norm.groupby("月份").净收益.mean()
    return [
        earned,
        prof(q[q["场景"] == "成本提高"]),
        prof(q[q["场景"] == "信息滞后"]),
        fees,
        l.min(),
        l.max(),
        norm["最大回撤"].max() * 100.0,
        (s > 0).sum(),
        norm["策略替换次数"].mean(),
        norm["持仓均值"].mean(),
    ]


labels = [
    "每小时净值变化",
    "成本提高",
    "信息滞后",
    "成本",
    "最低相位",
    "最高相位",
    "最大月内回撤%",
    "盈利月数",
    "月均替换次数",
    "名义金额",
]
reports = []
for period, start, stop in [
    ("全部", "2024-01", "2027-01"),
    ("探索", "2024-01", "2026-01"),
    ("本年", "2026-01", "2027-01"),
    ("近85天", "2026-10", "2027-01"),
]:
    scope = d[(d["月份"] >= start) & (d["月份"] < stop)]
    for names, q in scope.groupby(["预测时长", "调仓间隔", "规则"]):
        reports.append([period, *names, *stats(q)])
table = pd.DataFrame(reports, columns=["期段", "预测时长", "调仓间隔", "规则", *labels])
table.to_csv(p / "route-summary.csv", index=False, encoding="utf-8-sig")
for period in ("全部", "探索", "本年", "近85天"):
    x = table[table["期段"] == period].sort_values("每小时净值变化", ascending=False)
    print(period, x.iloc[:3, 1:11].round(3).values.tolist())
x = table[table["期段"] == "全部"]
print(x[(x["预测时长"] == 6) & (x["调仓间隔"] == 6)].iloc[:, 3:-1].round(3).to_string(index=False))
from pathlib import Path
import numpy as np, pandas as pd
from sim.regime_report import block_range

p = Path("evaluations/settled/factor-study/iteration/classification")
d = pd.read_csv(p / "dispatch.csv")
q = d[(d["预测时长"] == 6) & (d["调仓间隔"] == 6)]
keys = ["启动小时", "月份", "场景"]
b = q[q["规则"] == "混合估计并限制轮换"].set_index(keys)
summary = []
for tag in ("混合估计", "动量入选复核", "六类状态", "历史与风险", "所有策略等分"):
    a = q[q["规则"] == tag].set_index(keys)
    assert (a.index == b.index).all()
    for start, end in [
        ("2024-01", "2027-01"),
        ("2024-01", "2026-01"),
        ("2026-01", "2027-01"),
        ("2026-10", "2027-01"),
    ]:
        mask = (a.index.get_level_values("月份") >= start) & (a.index.get_level_values("月份") < end)
        for tier in ("正常", "成本提高", "信息滞后"):
            valid = mask & (a.index.get_level_values("场景") == tier)
            c = a[valid]
            z = b[valid]
            delta = z["净收益"] - c["净收益"]
            h = c["时长"].sum()
            change = delta.sum() / h
            saved = (c["费用"] - z["费用"]).sum() / h
            funding = (c["资金费"] - z["资金费"]).sum() / h
            market = change - saved - funding
            diff = delta.groupby(level="月份").mean()
            dur = c["时长"].groupby(level="月份").mean()
            low, high = block_range(diff.to_numpy(), dur.to_numpy(), 5000, 47523)
            phase = delta.groupby(level="启动小时").sum() / c["时长"].groupby(level="启动小时").sum()
            summary.append(
                [
                    start,
                    end,
                    tier,
                    tag,
                    c["净收益"].sum() / h,
                    z["净收益"].sum() / h,
                    change,
                    saved,
                    funding,
                    market,
                    (diff > 0).sum(),
                    len(diff),
                    (phase > 0).sum(),
                    phase.min(),
                    phase.max(),
                    low,
                    high,
                ]
            )
            if tier == "正常" and tag in ("混合估计", "动量入选复核"):
                print(start, end, tag, [round(float(x), 3) for x in summary[-1][6:]])
pd.DataFrame(
    summary,
    columns=[
        "起始月",
        "结束月不含",
        "成本条件",
        "对照",
        "原每小时",
        "新每小时",
        "增量",
        "成本节约",
        "资金费节约",
        "价格变化",
        "改善月数",
        "总月份",
        "改善启动数",
        "启动最低",
        "启动最高",
        "95区间下界",
        "95区间上界",
    ],
).to_csv(p / "route-deltas.csv", index=False, encoding="utf-8-sig")
