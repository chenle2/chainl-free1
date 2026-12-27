from pathlib import Path
import pandas as pd, numpy as np
from sim.regime_report import block_range

home = Path("evaluations/settled/factor-study/iteration/weekday")
d = pd.read_csv(home / "holdings.csv")
assert len(d) == 276480 and (d.耗尽 < 0).all()
key = d.groupby(["回看", "单边数量", "处理"])
idx = ["月", "时点", "情景"]
ref = key.get_group((336, 2, "按期")).set_index(idx).sort_index()
proof = pd.read_csv(home / "risks.csv")
proof = (
    proof[(proof["规则"] == "保留首次调仓") & (proof["筛选"] == "共同记录")]
    .rename(columns={"月份": "月", "启动": "时点", "条件": "情景"})
    .set_index(idx)
    .sort_index()
)
alternative = key.get_group((336, 2, "避开弱日")).set_index(idx).sort_index()
np.testing.assert_array_equal(proof.index, alternative.index)
np.testing.assert_allclose(proof.收益, alternative.净收益, rtol=0.0, atol=1.0e-6)
results = []
for (look, n, method), table in key:
    study = table.set_index(idx).sort_index()
    plain = key.get_group((look, n, "按期")).set_index(idx).sort_index()
    for name, start, end in (
        ("早期", "2023-01", "2024-01"),
        ("设计", "2024-01", "2026-01"),
        ("本年", "2026-01", "2027-01"),
        ("近期", "2026-10", "2027-01"),
        ("总体", "2024-01", "2027-01"),
    ):
        t = study.index.get_level_values(0)
        pick = (t >= start) & (t < end)
        base = ref[pick]
        std = plain[pick]
        after = study[pick]
        v = after.xs("常规", level=2)
        b = base.xs("常规", level=2)
        difference = after.净收益 - base.净收益
        net = difference.xs("常规", level=2)
        month = net.groupby(level=0).mean()
        durations = v.小时.groupby(level=0).mean()
        rate = after.净收益.groupby(level=2).sum() / after.小时.groupby(level=2).sum()
        shifts = net.groupby(level=1).sum() / v.小时.groupby(level=1).sum()
        lo, high = block_range(month.values, durations.values, 5000, 8021)
        hours = v.小时.sum()
        results.append(
            [
                look,
                n,
                method,
                name,
                b.净收益.sum() / hours,
                rate["常规"],
                net.sum() / hours,
                rate["加成本"],
                rate["延迟信号"],
                (v.净收益 - std.xs("常规", level=2).净收益).sum() / hours,
                (month > 0).sum(),
                len(month),
                (shifts > 0).sum(),
                lo,
                high,
                v.回撤.max() * 100,
                v.回撤.median() * 100,
                v.回撤.quantile(0.95) * 100,
                (b.费用 - v.费用).sum() / hours,
                (b.资金费 - v.资金费).sum() / hours,
                v.敞口.mean(),
            ]
        )
res = pd.DataFrame(
    results,
    columns=[
        "回看",
        "单边数",
        "规则",
        "评估段",
        "原收益",
        "现收益",
        "增量",
        "高成本收益",
        "滞后收益",
        "同参数跳过贡献",
        "获益月份",
        "月份",
        "获益启动数",
        "下界",
        "上界",
        "最高回撤",
        "中位回撤",
        "95回撤",
        "费用节省",
        "资金费节省",
        "平均敞口",
    ],
)
res.to_csv(home / "holdings-summary.csv", index=False, encoding="utf-8-sig")
for period in ("早期", "设计", "本年", "总体", "近期"):
    v = res[res.评估段 == period]
    print(period, v.nlargest(2, "现收益").iloc[:, [0, 1, 2, 5, 6, 9, 12, 13, 15]].round(4).values.tolist())
v = res[(res.回看 == 336) & (res.评估段 == "总体") & (res.规则 == "避开弱日")]
print(v.iloc[:, [1, 5, 6, 9, 12, 13, 15, 17]].round(4).to_string(index=False))
