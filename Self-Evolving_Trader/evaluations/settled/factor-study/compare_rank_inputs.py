from pathlib import Path
import numpy as np, pandas as pd
from sim.regime_report import block_range

p = Path("evaluations/settled/factor-study/iteration/weekday")
d = pd.read_csv(p / "trader-features.csv")
idx = ["月", "相位", "情景"]
groups = d.groupby(["调仓", "特征", "强度"])
ref = pd.read_csv(p / "risks.csv")
baseline = groups.get_group(("弱日不换仓", "固定规则", 1.0)).set_index(idx).sort_index()
control = (
    ref[(ref.筛选 == "共同记录") & (ref.规则 == "保留首次调仓")]
    .rename(columns={"月份": "月", "启动": "相位", "条件": "情景"})
    .set_index(idx)
    .sort_index()
)
assert baseline.index.equals(control.index)
np.testing.assert_allclose(baseline.净收益, control.收益, rtol=0.0, atol=1.0e-6)
rows = []
changes = {}
for (when, feature, k), part in groups:
    base = groups.get_group((when, "固定规则", 1.0)).set_index(idx).sort_index()
    fit = part.set_index(idx).sort_index()
    assert fit.index.equals(base.index)
    for name, left, right in (
        ("早期", "2023-01", "2024-01"),
        ("总体", "2024-01", "2027-01"),
        ("设计", "2024-01", "2026-01"),
        ("年内", "2026-01", "2027-01"),
        ("近85天", "2026-10", "2027-01"),
    ):
        months = fit.index.get_level_values(0)
        subset = (months >= left) & (months < right)
        a = base[subset]
        b = fit[subset]
        original = a.xs("常规", level=2)
        tested = b.xs("常规", level=2)
        diff = b.净收益 - a.净收益
        mean = diff.groupby(level=2).sum() / a.时长.groupby(level=2).sum()
        normal = diff.xs("常规", level=2)
        delta = normal.groupby(level=0).mean()
        phase = normal.groupby(level=1).sum() / original.时长.groupby(level=1).sum()
        h = original.时长.groupby(level=0).mean()
        lo, hi = block_range(delta.values, h.values, 5000, 3710)
        if name == "总体" and feature != "固定规则":
            changes[when, feature, k] = delta.values
            spans = h.values
        hours = original.时长.sum()
        fee = (original.费用 - tested.费用).sum() / hours
        carry = (original.资金费 - tested.资金费).sum() / hours
        rows.append(
            [
                when,
                feature,
                k,
                name,
                original.净收益.sum() / hours,
                tested.净收益.sum() / hours,
                mean["常规"],
                mean["加成本"],
                mean["延迟信号"],
                (phase > 0).sum(),
                phase.min(),
                (delta > 0).sum(),
                len(delta),
                lo,
                hi,
                fee,
                carry,
                mean["常规"] - fee - carry,
                tested.回撤.max() * 100,
                tested.回撤.quantile(0.95) * 100,
                tested.差异次数.mean(),
            ]
        )
values = np.stack(list(changes.values()), axis=1)
rate = values.sum(0) / spans.sum()
centered = values - spans[:, None] * rate
random = np.random.default_rng(27563)
indices = ((random.integers(0, 36, (10000, 12))[:, :, None] + np.arange(3)) % 36).reshape(10000, -1)
w = np.zeros((10000, 36))
np.add.at(w, (np.arange(len(w))[:, None], indices), 1.0)
x = (w @ centered) / (w @ spans)[:, None]
se = np.maximum(x.std(0, ddof=1), 1.0e-9)
peak = np.max(x / se, axis=1)
adjusted = {
    k: (1 + (peak >= rate[j] / se[j] - 1.0e-10).sum()) / (1 + len(peak)) for j, k in enumerate(changes)
}
s = pd.DataFrame(
    rows,
    columns=[
        "调仓",
        "特征",
        "幅度",
        "时段",
        "基准",
        "候选",
        "差额",
        "高成本",
        "信息滞后",
        "改善相位",
        "最差相位差",
        "改善月份",
        "总月份",
        "下界",
        "上界",
        "节省费用",
        "节省资金费",
        "价格变化",
        "最大回撤",
        "95%回撤",
        "调整次数",
    ],
)
s["多重校正单侧p"] = [adjusted.get((r[0], r[1], r[2])) if r[3] == "总体" else None for r in rows]
s.round(8).to_csv(p / "trade-summary.csv", index=False, encoding="utf-8-sig")
for mode, t in s[s.时段 == "总体"].groupby("调仓"):
    print(
        mode,
        t.nlargest(3, "候选").iloc[:, [1, 2, 5, 6, 7, 8, 9, 11, 13, 18, 21]].round(4).to_string(index=False),
    )
    latest = s[(s.调仓 == mode) & (s.时段 == "设计")].nlargest(1, "候选").iloc[0]
    print(
        s[(s.调仓 == mode) & (s.特征 == latest.特征) & (s.幅度 == latest.幅度)]
        .iloc[:, [1, 2, 3, 5, 6]]
        .round(4)
        .to_string(index=False)
    )
