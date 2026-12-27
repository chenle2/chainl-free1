from pathlib import Path
import pandas as pd, numpy as np
from sim.regime_report import block_range

p = Path("evaluations/settled/factor-study/iteration/classification")


def decode(file):
    d = pd.read_csv(p / ("v7-stability" + file + ".csv"))
    parts = d.对照.str.split("[-@]", expand=True)
    d["周期"] = parts[0].astype(int)
    d["变体"] = parts[1]
    d["时点"] = parts[2].astype(int)
    return d


d = decode("")
m = decode("-months")
ref = pd.read_csv(p / "v7-phases.csv")
keys = ["周期", "信号滞后", "价差", "延迟", "时点"]
q = d[d.变体 == "常规"].set_index(keys).sort_index()
info = []
for method in ["仅保留主策略", "保留一小时"]:
    r = d[d.变体 == method].set_index(keys).sort_index()
    assert r.index.equals(q.index)
    for h in [24, 48, 72]:
        a = q.loc[h]
        b = r.loc[h]
        month = m[(m["周期"] == h) & (m["信号滞后"] == 1) & (m["延迟"] == 0) & (m["价差"] == 4)]
        for case in (0, 1):
            if case == 0:
                mask = (
                    (a.index.get_level_values("价差") == 4)
                    & (a.index.get_level_values("延迟") == 0)
                    & (a.index.get_level_values("信号滞后") == 1)
                )
                base, act = a[mask], b[mask]
            else:
                base, act = a, b
            delta = act.每小时净收益 - base.每小时净收益
            save = (base.核对期费用 - act.核对期费用) / base.小时
            funding = (base.核对期资金费 - act.核对期资金费) / base.小时
            rows = month.groupby(["变体", "月份"]).净收益.mean()
            dur = month.groupby("月份").时长.mean().values
            diff = rows[method] - rows["常规"]
            lo, hi = block_range(diff.to_numpy(), dur, 5000, 267)
            info.append(
                [
                    method,
                    h,
                    "基础" if case == 0 else "含压力",
                    len(act),
                    base.每小时净收益.mean(),
                    act.每小时净收益.mean(),
                    delta.mean(),
                    save.mean(),
                    funding.mean(),
                    (delta - save - funding).mean(),
                    int((act.每小时净收益 > 0).sum()),
                    int((delta > 0).sum()),
                    act.每小时净收益.min(),
                    act.每小时净收益.max(),
                    base.回撤.max() * 100,
                    act.回撤.max() * 100,
                    int((diff > 0).sum()) if not case else None,
                    lo if not case else None,
                    hi if not case else None,
                ]
            )
s = pd.DataFrame(
    info,
    columns=[
        "规则",
        "周期间隔",
        "情景",
        "对照组数",
        "控制组平均",
        "新平均",
        "增量",
        "费用节省",
        "资金费节省",
        "价格变化",
        "正收益起点",
        "改善起点",
        "最差起点",
        "最好起点",
        "控制最大回撤%",
        "新最大回撤%",
        "改善月数",
        "配对下界",
        "配对上界",
    ],
)
s.to_csv(p / "v7-checks.csv", index=False, encoding="utf-8-sig")
print(s.iloc[:6].round(4).to_string(index=False))
print(s.iloc[6:, [1, 2, 5, 6, 10, 11]].round(4).to_string(index=False))
