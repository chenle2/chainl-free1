from pathlib import Path
import pandas as pd, numpy as np

p = Path("evaluations/settled/factor-study/iteration/classification")
d = pd.read_csv(p / "v7-exit-signal.csv")
old = pd.read_csv(p / "v7-stability.csv")
assert len(d) == 1440
keys = ["信号滞后", "价差", "延迟", "对照"]
i = d.set_index(keys)
g = old[old.对照.str.startswith("24-")].set_index(keys)
np.testing.assert_allclose(g.每小时净收益, i.loc[g.index].每小时净收益, rtol=0, atol=1.0e-7)
out = []
for label in ("常规", "保留一小时", "依据信号延续", "温和延续", "仅保留主策略"):
    for case in ("通常", "含压力"):
        section = d[d.对照.str.startswith("24-" + label + "@")]
        if case == "通常":
            section = section[(section.价差 == 4) & (section.延迟 == 0) & (section.信号滞后 == 1)]
        net = section.每小时净收益.to_numpy()
        out.append(
            [
                label,
                case,
                len(section),
                net.mean(),
                net.min(),
                net.max(),
                np.sum(net > 0),
                section.核对期费用.mean(),
                section.核对期笔数.mean(),
                section.回撤.max() * 100,
            ]
        )
summary = pd.DataFrame(
    out,
    columns=[
        "规则",
        "情景",
        "数量",
        "均值",
        "最小",
        "最大",
        "正收益数量",
        "费用均值",
        "平均成交数",
        "最大回撤%",
    ],
)
summary.to_csv(p / "v7-end-summary.csv", index=False, encoding="utf-8-sig")
print(summary.round(4).to_string(index=False))
