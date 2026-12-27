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
    assert proof["inputs"] == sha(
        ROOT / (f"verified-{year}.json" if mode == "ordered" else "refit-2023.json")
    )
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
    np.testing.assert_allclose(
        m.assign(差额=missing).groupby(key).差额.sum().reindex(a.index, fill_value=0),
        a.未成交名义额,
        atol=1.0e-6,
    )
    ex = read("settlement")
    exits = read("closing")
    assert proof["issues"] == 0 and proof["criteria"] == sha(ROOT / "scheduled-exit.json")
    assert exits.耗时秒.between(60, 2520).all() and (exits.耗时秒 % 60 == 0).all()
    np.testing.assert_allclose(exits.成交价 * abs(exits.数量), exits.名义额, rtol=1.0e-8)
    np.testing.assert_array_equal(exits.groupby(key).size().reindex(a.index, fill_value=0), a.计划平仓)
    np.testing.assert_array_equal(ex.groupby(key).size().reindex(a.index, fill_value=0), a.到期)
    if len(ex):
        np.testing.assert_allclose(
            ex.groupby(key).成本.sum().reindex(a.index, fill_value=0), a.到期成本, rtol=1.0e-8
        )
    np.testing.assert_allclose(a.交易成本, a.手续费 + a.冲击 + a.成交时点价差 + a.到期成本, atol=1.0e-6)
    np.testing.assert_allclose(pred.min(axis=1), a.最差日, atol=1.0e-6)
    print("期末", int(exits.耗时秒.max()), "到期", ex.合约.value_counts().to_dict())
    print(mode, year, len(r), len(c), pred.shape, r.iloc[:, 15:21].sum().tolist(), len(m))
    return r, c, m, pred


def weekday(y, branch):
    d = ROOT / "weekday"
    p = f"week{y}-{branch}"
    proof = json.loads((d / (p + ".json")).read_text())
    assert proof["criteria"] == sha(ROOT / "scheduled-exit.json")
    assert proof["inputs"] == sha(ROOT / ("repaired.json" if branch == "expanded" else "refit-2023.json"))
    assert all(sha(d / n) == v for n, v in proof["proof"].items())

    def frame(s):
        return pd.read_csv(d / (p + s + ".csv"), encoding="utf-8-sig")

    r = frame("")
    keys = r.columns[:4].tolist()
    assert not r.duplicated(keys).any() and len(r) == proof["rows"] and len(r) + len(frame("-issues")) == 8640
    assert r.容量受限估价.sum() == 0
    stats = r.set_index(keys)
    m = frame("-gaps")
    for col, s in [("部分成交", "部分"), ("未成交", "未成交")]:
        np.testing.assert_array_equal(
            stats[col], m[m.状态 == s].groupby(keys).size().reindex(stats.index, fill_value=0)
        )
    b = frame("-coins")
    daily = frame("-daily")
    assert not b.duplicated(keys + ["币种"]).any() and not daily.duplicated(keys + ["日期"]).any()
    for data in [b, daily]:
        np.testing.assert_allclose(
            stats.重算净收益,
            data.groupby(keys).净收益.sum().reindex(stats.index, fill_value=0),
            rtol=0,
            atol=1.0e-6,
        )
    assert (daily.groupby(keys).size().reindex(stats.index) * 24 == stats.时长).all()
    closing = frame("-closing")
    assert closing.耗时秒.between(60, 42 * 60).all() and (closing.耗时秒 % 60 == 0).all()
    np.testing.assert_array_equal(
        closing.groupby(keys).size().reindex(stats.index, fill_value=0), stats.预定平仓
    )
    np.testing.assert_allclose(abs(closing.数量) * closing.成交价, closing.名义额, rtol=1.0e-10)
    assert (r["订单数"] == r[["首分钟", "预定平仓", "多分钟", "到期"]].sum(1)).all()
    print(
        y,
        branch,
        len(r),
        int(r.订单数.sum()),
        len(b),
        len(daily),
        len(m),
        len(closing),
        int((closing.耗时秒 > 1800).sum()),
        closing.耗时秒.max(),
        r.到期.sum(),
        r.未成交.sum(),
    )
    return r, daily, b, closing


import math, csv
from sim.group_ledger import frozen

OUTPUT = ROOT / "calibrated-four"
STYLES = ["原公式", "复核空头", "只加持仓", "复核空头和持仓"]
ADJUSTMENTS = ["按期调仓", "避开本起点弱日", "共同弱日首次保留", "持仓相对全体", "方向冲突停用"]
KEYS = [
    "年",
    "类型",
    "排除LAB",
    "仓位",
    "方案",
    "启动",
    "延迟",
    "小时",
    "净收益",
    "回撤",
    "最差日",
    "交易成本",
    "资金费净支出",
    "平均持仓",
    "调仓额",
    "未成交额",
    "成交数",
    "部分成交",
    "未成交",
    "到期",
    "首位合约",
    "贡献",
    "盈利月",
    "最低月",
    "最高月",
]


def row(key, earnings, coins, stats):
    total = math.fsum(earnings)
    assert abs(total - math.fsum(coins.values())) < 1.0e-6
    months = pd.date_range(f"{key[0]}-01-01", periods=len(earnings), freq="D").month
    sums = [math.fsum(earnings[months == i]) for i in range(1, 13)]
    sym = sorted(coins, key=lambda q: (-coins[q], q))[0]
    assert len(sums) == 12 and len(stats) == 10 and len(key) == 7
    dd, *rest = stats
    return [
        *key,
        len(earnings) * 24,
        total,
        dd,
        float(min(earnings)),
        *rest,
        sym,
        coins[sym],
        sum(x > 0 for x in sums),
        min(sums),
        max(sums),
    ]


def annual_rows(year, mode):
    r, c, _, v = verify(year, mode)
    keys = r.columns[:7].tolist()
    names = quad(r)
    groups = {k: dict(zip(f.合约, f.净收益, strict=True)) for k, f in c.groupby(keys, sort=False)}
    out = []
    for i, u in r.iterrows():
        k = tuple(u[p] for p in keys)
        key = [year, names[k[2]], int(k[1]), int(k[5] == "复投"), STYLES.index(k[3]), int(k[4]), int(k[6])]
        fields = [
            "最大回撤%",
            "交易成本",
            "资金费支出",
            "名义持仓",
            "调仓名义额",
            "未成交名义额",
            "成交笔数",
            "部分成交",
            "保留原仓",
            "到期",
        ]
        stats = [float(u[name]) if j < 6 else int(u[name]) for j, name in enumerate(fields)]
        out.append(row(key, v[i], groups[k], stats))
    assert len(out) == (576 if year == 2026 else 288)
    return out


def quad(r):
    keys = list(r.组合.unique())
    assert set(keys) == {
        "confirm-adaptive-6h-direction-first-selloff-momentum",
        "confirm-relative-adaptive-6h-direction-first-selloff-momentum",
    }
    return {k: ("relative" if "relative-" in k else "adaptive") for k in keys}


def monthly_rows(year):
    r, days, assets, _ = weekday(year, "chronological" if year <= 2024 else "expanded")
    keys = ["方案", "启动", "延迟"]
    blocks = {k: f.sort_values("日期").净收益.to_numpy() for k, f in days.groupby(keys, sort=False)}
    merged = assets.groupby(keys + ["币种"], sort=False).净收益.sum().reset_index()
    names = {k: dict(zip(f.币种, f.净收益, strict=True)) for k, f in merged.groupby(keys, sort=False)}
    out = []
    for k, f in r.groupby(keys, sort=False):
        assert len(f) == 12 and f.月份.nunique() == 12 and f.时长.sum() == len(blocks[k]) * 24
        key = [year, "schedule", 0, 0, ADJUSTMENTS.index(k[0]), int(k[1]), int(k[2])]
        stats = [
            f["回撤%"].max(),
            math.fsum(f.交易扣减),
            math.fsum(f.资金费),
            math.fsum(f.平均持仓 * f.时长) / f.时长.sum(),
            math.fsum(f.调仓名义额),
            math.fsum(f.未成交名义额),
            int(f.订单数.sum()),
            int(f.部分成交.sum()),
            int(f.未成交.sum()),
            int(f.到期.sum()),
        ]
        out.append(row(key, blocks[k], names[k], stats))
    assert len(out) == 720
    return out


def main():
    OUTPUT.mkdir(exist_ok=True)
    required = [
        "scheduled-exit.json",
        "repaired.json",
        "refit.json",
        "signal-adjusted.json",
        "support.json",
        "repair-policy.json",
        "weekday/revised.json",
    ]
    rows = []
    required.extend(
        [
            "fixed-2023.json",
            "midnight-2023.json",
            "check-2023.json",
            "refit-2023.json",
            "weekday/chronological.json",
        ]
    )
    for year in (2023, 2024, 2025, 2026):
        mode = "ordered" if year == 2026 else "chronological"
        wk = "chronological" if year <= 2024 else "expanded"
        required.extend([f"{mode}-{year}/proof.json", f"weekday/week{year}-{wk}.json"])
        rows.extend(annual_rows(year, mode))
        rows.extend(monthly_rows(year))
    output = OUTPUT / "trials.csv"
    assert len(rows) == 4320 and all(len(r) == len(KEYS) for r in rows)
    with output.with_suffix(".tmp").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(KEYS)
        for r in sorted(rows):
            w.writerow([format(v, ".7f") if isinstance(v, (float, np.floating)) else str(v) for v in r])
    output.with_suffix(".tmp").replace(output)
    identity = {key: sha(ROOT / key) for key in required}
    correction = json.loads((ROOT / "repaired.json").read_text())
    assert correction["issues"] == 0
    metadata = dict(
        checks=sum(v["hours"] for v in correction["months"].values()),
        minute_edits=correction["minutes"],
        hour_edits=correction["hours"],
    )
    early = json.loads((ROOT / "fixed-2023.json").read_text())
    assert early["checks"] == 175200 and early["criteria"] == identity["check-2023.json"]
    metadata["checks"] += early["checks"]
    metadata["minute_edits"] += early["changes"]
    metadata["hour_edits"] += early["periods"][0][1]
    metadata["overlap"] = early["periods"][1][1]
    frozen(
        OUTPUT / "trials.json",
        dict(
            files=identity, sha256=sha(output), rows=len(rows), quality=metadata, source=sha(Path(__file__))
        ),
    )
    print(len(rows), sha(output), metadata)


if __name__ == "__main__":
    main()
