from __future__ import annotations
import math
import csv, json
from pathlib import Path
from sim.group_ledger import frozen
from sim.regime_observation import digest
import numpy as np, pandas as pd

ROOT = Path("evaluations/settled/factor-study/iteration/minute-fills")
sha = digest
MODELS = [
    "positions-6h",
    "positions-12h",
    "positions-24h",
    "relative-ratio-buffer",
    "global-accounts",
    "global-accounts-buffer",
]
LABELS = [
    "持仓差异 · 6 小时",
    "持仓差异 · 12 小时",
    "持仓差异 · 24 小时",
    "持仓差异 · 优先保留原仓",
    "全体账户逆向 · 6 小时",
    "全体账户逆向 · 优先保留原仓",
]


def check_pace(y):
    folder = ROOT / f"ranking-pace/{y}"
    proof = json.loads((folder / "proof.json").read_text())
    assert proof["root"] == sha(ROOT / "refit-2023.json") and proof["rule"] == sha(ROOT / "ranking-pace.json")
    assert all(sha(folder / name) == v for name, v in proof["files"].items())
    a = pd.read_csv(folder / "annual.csv")
    c = pd.read_csv(folder / "coins.csv")
    left = pd.read_csv(folder / "unavailable.csv")
    q = np.load(folder / "pnl.npz", allow_pickle=False)["values"]
    cols = list(a.columns[:4])
    mapping = a.set_index(cols)
    assert not a.duplicated(cols).any() and len(a) == 180 and proof["failures"] == 0 and len(q) == len(a)
    np.testing.assert_allclose(q.sum(1), a.净收益, atol=1.0e-6, rtol=0)
    np.testing.assert_allclose(q.min(1), a.最差日, atol=1.0e-6, rtol=0)
    np.testing.assert_allclose(a.净收益, a.每小时净收益 * a.小时, atol=1.0e-6, rtol=0)
    np.testing.assert_allclose(
        c.groupby(cols).净收益.sum().reindex(mapping.index), a.净收益, atol=1.0e-6, rtol=0
    )
    m = a.groupby(["模型", "起点"]).因数据不全暂停.first()
    np.testing.assert_array_equal(m, left.groupby(["模型", "起点"]).size().reindex(m.index, fill_value=0))
    z = a.groupby("模型")
    results = z.每小时净收益.agg(["size", "mean", "min", "max", lambda x: sum(x > 0)])
    results["回撤均值"] = z.最大回撤.mean()
    results["最大回撤"] = z.最大回撤.max()
    results["平均最差日"] = z.最差日.mean()
    results["暂停占比"] = z.因数据不全暂停.sum() / (z.因数据不全暂停.sum() + z.如期调仓.sum())
    results["成本每小时"] = z.交易成本.sum() / z.小时.sum()
    results["最大贡献合约"] = c.groupby(["模型", "合约"]).净收益.sum().unstack().idxmax(1)

    return a, c, q, results


def main():
    home = ROOT / "ranking-pace"
    rows = []
    source = {}
    attrib = []
    for stamp in ["2023", "2024", "2025", "2026", "2026-no-lab"]:
        a, c, day, summary = check_pace(stamp)
        y = int(stamp[:4])
        omit = int(len(stamp) > 4)
        months = pd.date_range(f"{y}-01-01", periods=day.shape[1]).month
        source[stamp] = sha(home / stamp / "proof.json")
        if omit:
            assert not (c.合约 == "LABUSDT").any()
        for name, label in zip(MODELS, LABELS, strict=True):
            period = int(name.split("-")[-1][:-1]) if name.startswith("positions") else 6
            arm = a[a.模型 == name]
            assert set(arm.起点) == set(range(period)) and set(arm.延迟) == {0, 60, 180}
            group = c[c.模型 == name]
            for lag in [-1, 0, 60, 180]:
                sample = arm if lag == -1 else arm[arm.延迟 == lag]
                totals = group if lag == -1 else group[group.延迟 == lag]
                n = len(sample)
                assert n == period * (3 if lag == -1 else 1)
                h = int(sample.小时.iloc[0])
                curve = day[sample.index].mean(axis=0)
                income = curve.sum()
                by_coin = totals.groupby("合约").净收益.sum() / n
                assert abs(by_coin.sum() - income) < 1.0e-6
                best = by_coin.nlargest(1).index[0]
                monthly = [curve[months == j].sum() for j in range(1, 13)]
                assert len(monthly) == 12 and abs(sample.每小时净收益.mean() - income / h) < 1.0e-9
                output = [
                    y,
                    omit,
                    lag,
                    name,
                    label,
                    period,
                    h,
                    n,
                    sample.每小时净收益.mean(),
                    sample.每小时净收益.min(),
                    sample.每小时净收益.max(),
                    int((sample.净收益 > 0).sum()),
                    sum(m > 0 for m in monthly),
                    sample.最大回撤.mean(),
                    sample.最大回撤.max(),
                    sample.最差日.min(),
                    sample.交易成本.mean() / h,
                    sample.资金费净支出.mean() / h,
                    sample.平均持仓.mean(),
                    sample.调仓额.mean() / h,
                    int(sample.因数据不全暂停.sum()),
                    int(sample.如期调仓.sum()),
                    best,
                    by_coin[best],
                    (income - by_coin[best]) / h,
                    (income - sum(sorted(curve)[-3:])) / h,
                ]
                rows.append(output)
                if lag == -1:
                    attrib.extend([y, omit, name, s, val] for s, val in by_coin.items())
        print(stamp, len(a), len(rows), flush=True)
    assert len(rows) == 120
    f = home / "evaluation.csv"
    header = "年 排除LAB 延迟 标识 策略 周期 小时 组合数 每小时 最低 最高 盈利组合 盈利月 平均回撤 最差回撤 最差日 交易成本每小时 资金费每小时 平均敞口 每小时调仓额 暂缓批次 有效调仓 主要合约 首项净收益 扣首项每小时 去掉最佳三日每小时".split()
    pd.DataFrame(rows, columns=header).to_csv(
        f, index=False, float_format="%.8f", encoding="utf-8-sig", lineterminator="\n"
    )
    p = home / "assets.csv"
    pd.DataFrame(attrib, columns=["年", "排除LAB", "标识", "合约", "收益"]).to_csv(
        p, index=False, float_format="%.8f", encoding="utf-8-sig", lineterminator="\n"
    )
    frozen(
        home / "evaluation.json",
        dict(
            criteria=sha(ROOT / "ranking-pace.json"),
            inputs=source,
            summary=sha(f),
            assets=sha(p),
            method=sha(Path(__file__)),
        ),
    )
    print(sha(f), len(rows))


if __name__ == "__main__":
    main()
