from __future__ import annotations
import calendar, math, json
from itertools import permutations, product
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
from sim.group_ledger import frozen
from sim.regime_observation import digest

ROOT = Path("evaluations/settled/factor-study/iteration/minute-fills")
BASE = ROOT / "rechecked-components"
FLAGS = [(2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1)]
NAMES = ["对照", "分批选币", "多空比例", "选币与比例", "相对收益参照", "选币与参照", "比例与参照", "全部"]


def read(y, excluded, mode):
    folder = (BASE if y < 2026 else ROOT / "components") / f"{mode}-{y}-{excluded}"
    sig = folder / "verified.json"
    evidence = json.loads(sig.read_text())
    assert evidence["criteria"] == digest(ROOT / "component-plan.json")
    if y < 2026:
        assert evidence["holdout"] == digest(ROOT / "check-2023.json") and evidence["upstream"] == digest(
            ROOT / "refit-2023.json"
        )
    assert evidence["failed"] == 0 and all(
        digest(folder / name) == identity for name, identity in evidence["files"].items()
    )
    frame = pd.read_csv(folder / "table.csv", encoding="utf-8-sig")
    contracts = pd.read_csv(folder / "coins.csv", encoding="utf-8-sig")
    pnl = np.load(folder / "days.npz", allow_pickle=False)["pnl"]
    lags = (0, 60, 180) if mode == "regular" else (180, 600)
    index = frame.columns[:6].tolist()
    assert len(frame) == evidence["rows"] == 6 * 8 * len(lags)
    assert set(map(tuple, frame[index].values)) == set(
        product([y], [excluded], [mode], range(6), range(8), lags)
    )
    assert (frame.最长平仓秒 <= 2520).all()
    assert np.isfinite(pnl).all() and pnl.shape == (
        len(frame),
        {2023: 365, 2024: 366, 2025: 365, 2026: 358}[y],
    )
    assert (frame.小时 == 24 * pnl.shape[1]).all()
    lookup = frame.set_index(index)
    assert not contracts.duplicated(index + ["合约"]).any()
    assert not excluded or (contracts.合约 != "LABUSDT").all()
    np.testing.assert_allclose(frame.净收益, pnl.sum(1), atol=1e-6, rtol=0)
    np.testing.assert_allclose(
        frame.净收益, contracts.groupby(index).净收益.sum().reindex(lookup.index), atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(frame.净收益, frame.每小时 * frame.小时, atol=1.0e-6, rtol=0)
    np.testing.assert_allclose(frame.最差日, pnl.min(1), atol=1.0e-6, rtol=0)
    if mode == "regular" and y < 2026:
        anchor = ROOT / f"chronological-{y}"
        proof0 = json.loads((anchor / "proof.json").read_text())
        assert proof0["inputs"] == digest(ROOT / "refit-2023.json") and proof0["issues"] == 0
        assert all(digest(anchor / name) == d for name, d in proof0["sources"].items())
        summary = pd.read_csv(anchor / "results.csv")
        data = np.load(anchor / "daily.npz", allow_pickle=False)["values"]
        for mask, candidate in [(0, "原公式"), (7, "只加持仓")]:
            a = summary[
                summary.组合.str.contains("relative") & (summary.仓位 == "固定") & (summary.方案 == candidate)
            ].sort_values(["启动", "延迟"])
            b = frame[frame.因素 == mask].sort_values(["启动", "延迟"])
            assert len(a) == len(b) == 18
            np.testing.assert_allclose(data[a.index], pnl[b.index], rtol=0, atol=1.0e-6)
            np.testing.assert_allclose(a.净收益, b.净收益, rtol=0, atol=1.0e-6)
            np.testing.assert_allclose(a["最大回撤%"], b.最大回撤, rtol=0, atol=1.0e-6)
            np.testing.assert_array_equal(a.成交笔数, b.交易次数)
    print(y, excluded, mode, len(frame), frame.交易次数.sum(), frame.到期.sum())
    return frame, pnl, contracts


def process(y, excluded, mode):
    f, pnl, coin = read(y, excluded, mode)
    groups = (
        [("常规", list(f.index))]
        if mode == "regular"
        else [(str(lag), list(f.index[f.延迟 == lag])) for lag in (180, 600)]
    )
    records = []
    attribution = []
    parts = []
    days = pnl.shape[1]
    t = pd.date_range(str(y) + "-01-01", periods=days)
    rng = np.random.default_rng(20261227)
    intervals = (rng.integers(0, days, size=(4000, (days + 27) // 28, 1)) + np.arange(28)).reshape(4000, -1)[
        :, :days
    ] % days
    for label, keys in groups:
        batch = f.loc[keys]
        arms = [g.sort_values(["启动", "延迟"]) for _, g in batch.groupby("因素", sort=True)]
        base = arms[0]
        daily = np.stack([pnl[arm.index].mean(axis=0) for arm in arms])
        rates = np.stack([arm.每小时.to_numpy() for arm in arms])
        np.testing.assert_allclose(daily.mean(1) / 24, rates.mean(1), atol=1e-7, rtol=0)
        selection = coin[coin.延迟.isin(batch.延迟.unique())]
        coin_matrix = selection.groupby(["因素", "合约"]).净收益.sum().unstack(fill_value=0) / len(base)
        for j, arm in enumerate(arms):
            assert (arm[["启动", "延迟"]].values == base[["启动", "延迟"]].values).all()
            delta = daily[j] - daily[0]
            differences = rates[j] - rates[0]
            difference = math.fsum(differences) / len(differences)
            monthly = [delta[t.month == i].sum() for i in range(1, 13)]
            bands = np.quantile(delta[intervals].mean(1) / 24, [0.025, 0.975])
            gain = coin_matrix.loc[j] - coin_matrix.loc[0]
            assert abs(gain.sum() - delta.sum()) < 1e-6
            records.append(
                [
                    y,
                    excluded,
                    label,
                    j,
                    NAMES[j],
                    len(base),
                    rates[j].mean(),
                    difference,
                    int((differences > 1.0e-8).sum()),
                    int((differences < -1.0e-8).sum()),
                    differences.min(),
                    differences.max(),
                    int(sum(v > 1e-7 for v in monthly)),
                    min(monthly),
                    max(monthly),
                    arm.最大回撤.mean(),
                    arm.最大回撤.mean() - base.最大回撤.mean(),
                    arm.最大回撤.max(),
                    arm.最差日.min(),
                    *bands,
                    arm.交易成本.mean() - base.交易成本.mean(),
                    arm.资金费.mean() - base.资金费.mean(),
                    arm.调仓额.mean() - base.调仓额.mean(),
                    gain.idxmax(),
                    gain.max(),
                    gain.idxmin(),
                    gain.min(),
                ]
            )
            for mon, change in enumerate(monthly, 1):
                parts.append([y, excluded, label, j, mon, change])
        exposure = np.zeros((3, days))
        for permutation in permutations(range(3)):
            prev = 0
            for k in permutation:
                now = prev | (1 << k)
                exposure[k] += (daily[now] - daily[prev]) / 6
                prev = now
        np.testing.assert_allclose(exposure.sum(0), daily[-1] - daily[0], atol=1.0e-7, rtol=0.0)
        for j in range(3):
            q = np.quantile(exposure[j][intervals].mean(1) / 24, [0.025, 0.975])
            attribution.append([y, excluded, label, 1 << j, NAMES[1 << j], exposure[j].mean() / 24, *q])
    return records, attribution, parts


def main():
    jobs = [(y, o, m) for y, o in FLAGS for m in ["regular", "pressure"]]
    groups = [process(*args) for args in jobs]
    report, parts, months = [sum((g[i] for g in groups), []) for i in range(3)]
    fields = ["年", "排除LAB", "条件", "编号", "变化"]
    head = [
        "组合数",
        "每小时",
        "增量",
        "改善",
        "下降",
        "最小增量",
        "最大增量",
        "改善月",
        "最差月增量",
        "最好月增量",
        "平均回撤",
        "回撤变化",
        "最差回撤",
        "最差日",
        "增量下界",
        "增量上界",
        "交易成本差",
        "资金费差",
        "调仓额差",
        "贡献最高",
        "最高",
        "贡献最低",
        "最低",
    ]
    results = pd.DataFrame(report, columns=fields + head)
    available = []
    for group in range(1, 8):
        z = results[results.编号 == group]
        a = z[z.条件 == "常规"]
        ok = bool((a.增量 > 0).all() and (a.回撤变化 <= 1).all() and (a[a.年 == 2023].改善 >= 12).all())
        pressure = bool(ok and (z.增量 > 0).all())
        available.append(
            [
                group,
                NAMES[group],
                int(ok),
                int(pressure),
                a.增量.min(),
                z.增量.min(),
                int(pressure and group in (1, 5)),
            ]
        )
    output = {}
    for name, data in [
        ("report", results),
        ("effects", pd.DataFrame(parts, columns=fields + ["平均边际贡献", "下界", "上界"])),
        ("months", pd.DataFrame(months, columns=fields[:4] + ["月份", "增量"])),
        (
            "screen",
            pd.DataFrame(
                available,
                columns=[
                    "编号",
                    "变化",
                    "通过常规",
                    "通过压力",
                    "最差常规平均增量",
                    "最差平均增量",
                    "事前候选通过验证",
                ],
            ),
        ),
    ]:
        p = BASE / (name + ".csv")
        data.to_csv(p, encoding="utf-8-sig", float_format="%.9f", lineterminator="\n", index=False)
        output[p.name] = digest(p)
    print(
        results[results.条件 == "常规"].pivot(index="编号", columns=["年", "排除LAB"], values="增量").round(5)
    )
    print(available)
    frozen(
        BASE / "conclusion.json",
        dict(
            holdout=digest(ROOT / "check-2023.json"),
            upstream=digest(ROOT / "refit-2023.json"),
            conditions=digest(ROOT / "component-stress.json"),
            program=digest(Path(__file__)),
            evidence={
                f"{m}-{y}-{o}": digest(
                    (BASE if y < 2026 else ROOT / "components") / f"{m}-{y}-{o}/verified.json"
                )
                for y, o, m in jobs
            },
            outputs=output,
        ),
    )


if __name__ == "__main__":
    main()
