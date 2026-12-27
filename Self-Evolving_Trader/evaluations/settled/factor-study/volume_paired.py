from __future__ import annotations
import json, sys, hashlib
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("evaluations/settled/factor-study/iteration/minute-fills")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(year, mode):
    folder = ROOT / f"{mode}-{year}"
    proof = json.loads((folder / "proof.json").read_text())
    assert proof["inputs"] == sha(ROOT / f"verified-{year}.json")
    for name, s in proof["sources"].items():
        assert s == sha(folder / name)
    read = lambda n: pd.read_csv(folder / f"{n}.csv", encoding="utf-8-sig")
    r = read("results")
    c = read("coins")
    m = read("gaps")
    pred = np.load(folder / "daily.npz", allow_pickle=False)["values"]
    key = r.columns[:7].tolist()
    assert (
        r.duplicated(key).sum() == 0
        and c.duplicated([*key, "合约"]).sum() == 0
        and len(r) == proof["policies"]
        and len(m) == proof.get("affected", proof.get("missing"))
    )
    assert set(c["排除LAB"].unique()) == set(r["排除LAB"].unique())
    assert not ((c["排除LAB"] == 1) & (c["合约"] == "LABUSDT") & (abs(c["净收益"]) > 1.0e-8)).any()
    assert (
        pred.shape == (len(r), int(r["小时"].iat[0] // 24))
        and np.isfinite(pred).all()
        and (pred.shape[1] * 24 == r["小时"]).all()
    )
    a = r.set_index(key)
    np.testing.assert_allclose(
        c.groupby(key)["净收益"].sum().reindex(a.index), a["净收益"], rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(pred.sum(1), a["净收益"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(r["复算每小时"] * r["小时"], r["净收益"], rtol=0, atol=1e-6)
    assert (r.iloc[:, 16:21].sum(axis=1) == r["成交笔数"]).all()
    if mode.startswith("bounded"):
        assert (r["估价"] == 0).all()
        assert (m.duplicated([*key, "时间", "合约"])).sum() == 0
        np.testing.assert_array_equal(
            m.groupby(key)["时间"].size().reindex(a.index, fill_value=0), a["部分成交"] + a["保留原仓"]
        )
        np.testing.assert_allclose(m["成交后"] - m["原持仓"], m["成交数量"], rtol=0, atol=1e-7)
        assert ((m["目标"] - m["原持仓"]) * m["成交数量"] >= 0).all()
        assert (abs(m["成交数量"]) < abs(m["目标"] - m["原持仓"])).all()
        assert ((m["状态"] == "未成交") == (m["成交数量"] == 0)).all()
        missing = abs(m["目标"] - m["成交后"]) * m["参考价"]
        print(
            m.assign(差额=missing)
            .groupby(["资金限制", "状态"])
            .差额.agg(["count", "sum", "mean", "max"])
            .round(3)
            .to_string()
        )
    print(mode, year, len(r), len(c), pred.shape, r.iloc[:, 15:21].sum().tolist(), len(m))
    return r, c, m, pred


def compact(r):
    x = r.copy()
    x["组合"] = x["组合"].str.split("-").str[1]
    cols = ["复算每小时", "最大回撤%", "交易成本", "资金费支出", "名义持仓", "成交笔数"]
    e = x.groupby(["排除LAB", "组合", "仓位", "方案"], sort=False)
    d = e[cols].mean()
    d.insert(1, "最小", e.复算每小时.min())
    d.insert(2, "最大", e.复算每小时.max())
    return d.round(4)


def block_sampler(d, n, seed=20261226):
    rng = np.random.default_rng(seed)
    take = rng.integers(0, d, size=(4000, (d + n - 1) // n), dtype=np.int32)
    return ((take[:, :, None] + np.arange(n, dtype=np.int32)) % d).reshape(len(take), -1)[:, :d]


def treatment(r, c, values, year):
    phase = ["启动", "延迟"]
    opportunity = []
    slices = []
    factors = []
    correction = ["原公式", "复核空头", "复核空头和持仓", "只加持仓"]
    phases = [(i, j) for i in range(6) for j in (0, 60, 180)]
    points = values.shape[1]
    month = pd.date_range(str(year) + "-01-01", periods=points, freq="D")
    groups = [(month.month == i) for i in range(1, 13)]
    trials = [block_sampler(points, d) for d in [7, 28]]
    for (omit, full, cap), pool in r.groupby(["排除LAB", "组合", "仓位"]):
        group = full.split("-")[1]
        select = c[(c.排除LAB == omit) & (c.组合 == full) & (c.仓位 == cap)]
        byname = select.groupby(["方案", "合约"])["净收益"].sum().unstack(fill_value=0) / len(phases)
        for new, old in [(1, 0), (2, 1), (2, 0), (3, 0), (2, 3), (3, 1)]:
            if not {correction[new], correction[old]}.issubset(set(pool.方案)):
                continue
            arm = pool[pool.方案 == correction[new]].sort_values(phase)
            base = pool[pool.方案 == correction[old]].sort_values(phase)
            assert list(map(tuple, arm[phase].values)) == list(map(tuple, base[phase].values)) == phases
            delta = arm.复算每小时.to_numpy() - base.复算每小时.to_numpy()
            daily = values[arm.index].mean(axis=0)
            baseline = values[base.index].mean(axis=0)
            pairs = daily - baseline
            ratio = delta.mean()
            assert abs(ratio - pairs.mean() / 24) < 1.0e-8
            pnl = [daily[k].sum() for k in groups]
            diff = [pairs[k].sum() for k in groups]
            key = [year, omit, group, cap, correction[old], correction[new]]
            financial = byname.loc[correction[new]]
            edge = financial - byname.loc[correction[old]]
            assert abs(financial.sum() - daily.sum()) < 1.0e-5 and abs(edge.sum() - pairs.sum()) < 1.0e-5
            ranges = np.r_[
                [np.quantile(pairs[indices].mean(axis=1) / 24, [0.025, 0.975]) for indices in trials]
            ].ravel()
            candidate_check = bool(
                ratio > 0
                and (delta > 0).sum() >= 12
                and arm["最大回撤%"].mean() <= base["最大回撤%"].mean() + 1
            )
            opportunity.append(
                [
                    *key,
                    baseline.mean() / 24,
                    daily.mean() / 24,
                    ratio,
                    (delta > 0).sum(),
                    delta.min(),
                    delta.max(),
                    sum(np.array(pnl) > 0),
                    sum(np.array(diff) > 0),
                    min(diff),
                    max(diff),
                    min(daily),
                    max(daily),
                    np.mean(daily > 0),
                    base["最大回撤%"].mean(),
                    arm["最大回撤%"].mean(),
                    arm["最大回撤%"].max(),
                    financial.idxmax(),
                    financial.max(),
                    financial.max() / daily.sum() if daily.sum() > 0 else None,
                    edge.idxmax(),
                    edge.max(),
                    (pairs.sum() - edge.max()) / (24 * points),
                    *ranges,
                    candidate_check,
                ]
            )
            for k, d in enumerate(groups):
                slices.append([*key, k + 1, int(d.sum()) * 24, pnl[k], pnl[k] - diff[k], diff[k]])
            for symbol in financial.index:
                factors.append([*key, symbol, financial[symbol], edge[symbol]])
    header = ["年度", "排除LAB", "组合", "仓位", "对照", "候选"]
    return (
        pd.DataFrame(
            opportunity,
            columns=header
            + [
                "对照每小时",
                "候选每小时",
                "增量",
                "改善路径",
                "最小增益",
                "最大增益",
                "盈利月",
                "改善月",
                "最低月增量",
                "最高月增量",
                "最低日",
                "最高日",
                "盈利日比例",
                "原平均回撤",
                "平均回撤",
                "最差回撤",
                "首位合约",
                "首位收益",
                "首位占比",
                "首位增益币",
                "最高贡献",
                "扣最高贡献小时增量",
                "周下限",
                "周上限",
                "四周下限",
                "四周上限",
                "通过单组复核",
            ],
        ),
        pd.DataFrame(slices, columns=header + ["月", "小时", "候选净收益", "对照净收益", "增量"]),
        pd.DataFrame(factors, columns=header + ["合约", "候选净收益", "增量"]),
    )


def review(year):
    records, contracts, _, series = verify(year, "bounded")
    estimates, positions, _, daily = verify(year, "bounded-single")
    criteria = ROOT / "isolated-neutral.json"
    assert sha(criteria) == json.loads((ROOT / f"bounded-single-{year}/proof.json").read_text())["criteria"]
    for name, proof in json.loads(criteria.read_text())["sources"].items():
        assert sha(ROOT / name) == proof
    r = pd.concat([records, estimates], ignore_index=True)
    c = pd.concat([contracts, positions], ignore_index=True)
    y = np.vstack([series, daily])
    assert (
        not r.duplicated(list(r.columns[:7])).any()
        and len(r) == 576
        and (r.到期 >= 0).all()
        and r.估价.sum() == 0
    )
    return treatment(r, c, y, year)


def save(year):
    frames = review(year)
    meta = {}
    for name, f in zip(["paired", "monthly", "attribution"], frames, strict=True):
        file = ROOT / f"{name}-{year}.csv"
        f.to_csv(file, encoding="utf-8-sig", lineterminator="\n", index=False, float_format="%.9f")
        meta[name] = sha(file)
    print(meta)
    pre = frames[0]
    print(
        pre.loc[
            (pre.组合 == "relative") & (pre.仓位 == "固定") & (pre.对照 == "只加持仓"),
            ["排除LAB", "对照每小时", "候选每小时", "增量", "改善路径", "改善月", "通过单组复核"],
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    save(int(sys.argv[1]))
