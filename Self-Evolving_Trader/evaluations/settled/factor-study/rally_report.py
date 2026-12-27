from __future__ import annotations
import numpy as np, pandas as pd, math
from pathlib import Path
from sim.regime_observation import digest
from sim.group_ledger import read, frozen

BASE = Path("evaluations/settled/factor-study/iteration/minute-fills")
STORE = BASE / "broad-rally"
CASES = ((2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1))


def calculate(year, omit, tier):
    data = STORE / f"{tier}-{year}-{omit}"
    identity = read(data / "verified.json")
    assert identity["criteria"] == digest(BASE / "broad-rally.json") and identity["failed"] == 0
    assert all(digest(data / name) == sha for name, sha in identity["files"].items())
    r = pd.read_csv(data / "table.csv")
    c = pd.read_csv(data / "coins.csv")
    e = pd.read_csv(data / "events.csv")
    book = np.load(data / "days.npz", allow_pickle=False)
    net = book["hourly"]
    daily = book["pnl"]
    keys = list(r.columns[:6])
    assert len(r) == identity["rows"] == (144 if tier == "regular" else 96)
    assert not r.duplicated(keys).any() and not c.duplicated([*keys, "合约"]).any()
    assert len(e) == r.groupby(["启动", "因素"]).调仓变化.first().sum()
    assert (e.上涨比例 >= 0.8).all() and (e.此前净仓位 < -0.05).all()
    assert (e[e.因素 >= 5].修订净仓位 > e[e.因素 >= 5].此前净仓位).all()
    np.testing.assert_allclose(net.reshape(*daily.shape, 24).sum(2), daily, rtol=0, atol=1.0e-6)
    np.testing.assert_allclose(daily.sum(1), r.净收益, rtol=0, atol=1.0e-6)
    np.testing.assert_allclose(
        c.groupby(keys).净收益.sum().reindex(r.set_index(keys).index), r.净收益, rtol=0, atol=1.0e-6
    )
    nav = 10000.0 + np.column_stack((np.zeros(len(r)), np.cumsum(net, axis=1)))
    risk = 100.0 * (1.0 - nav / np.maximum.accumulate(nav, axis=1))
    np.testing.assert_allclose(risk.max(1), r.最大回撤, rtol=0, atol=1.0e-6)
    records = []
    slices = []
    dates = pd.date_range(f"{year}-01-01", periods=daily.shape[1])
    width = len(dates)
    rng = np.random.default_rng(33501)
    indices = (rng.integers(0, width, size=(4000, (width + 27) // 28, 1)) + np.arange(28)).reshape(4000, -1)[
        :, :width
    ] % width
    for mode, batch in [("常规", r)] if tier == "regular" else [(str(k), r[r.延迟 == k]) for k in (180, 600)]:
        g = [batch[batch.因素 == k].sort_values(["启动", "延迟"]) for k in range(8)]
        for i, base in enumerate([0, 0, 0, 1, 2, 0, 1, 2]):
            variant = g[i]
            against = g[base]
            cond = variant.index
            old = against.index
            assert np.array_equal(variant[["启动", "延迟"]].values, against[["启动", "延迟"]].values)
            direct = variant.每小时.to_numpy() - against.每小时.to_numpy()
            diff = net[cond] - net[old]
            diff_day = daily[cond] - daily[old]
            pair = diff_day.mean(0)
            interval = np.quantile(pair[indices].mean(1) / 24.0, [0.025, 0.975])
            months = [pair[dates.month == j].sum() for j in range(1, 13)]
            alpha = variant.每小时.to_numpy() - g[0].每小时.to_numpy()
            beta = variant.最大回撤.to_numpy() - g[0].最大回撤.to_numpy()
            prefer = net[old] < 0
            opportunity = diff[~prefer].sum() / diff.size
            avoided = diff[prefer].sum() / diff.size
            assert abs(avoided + opportunity - direct.mean()) < 1.0e-7
            active = variant.调仓变化.mean()
            records.append(
                [
                    year,
                    omit,
                    mode,
                    i,
                    base,
                    len(cond),
                    variant.每小时.mean(),
                    alpha.mean(),
                    int((alpha > 1.0e-8).sum()),
                    variant.最大回撤.mean(),
                    beta.mean(),
                    variant.最差日.min(),
                    direct.mean(),
                    int((direct > 1.0e-8).sum()),
                    int(sum(v > 1.0e-7 for v in months)),
                    *interval,
                    avoided,
                    opportunity,
                    active,
                    variant.交易成本.mean() - against.交易成本.mean(),
                    variant.资金费.mean() - against.资金费.mean(),
                    variant.平均持仓.mean() - against.平均持仓.mean(),
                ]
            )
            for m, x in enumerate(months, 1):
                slices.append([year, omit, mode, i, base, m, x])
    return records, slices


def run():
    all_ids = [(y, o, j) for y, o in CASES for j in ("regular", "pressure")]
    results = [calculate(*row) for row in all_ids]
    rec, parts = [sum([r[i] for r in results], []) for i in range(2)]
    fields = "年 排除LAB 条件 版本 直接对照 组合数 每小时 增量 胜原版 平均回撤 回撤变化 最差日 相对直接对照 胜对照 改善月 区间下 区间上 原亏损小时增量 原盈利或持平小时增量 改仓数 交易成本差 资金费差 持仓差".split()
    scores = pd.DataFrame(rec, columns=fields)
    available = []
    for j in range(1, 8):
        arm = scores[scores.版本 == j]
        normal = arm[arm.条件 == "常规"]
        keep = (normal.增量 > 0).all() and (normal.回撤变化 <= 1.0).all()
        robust = keep and (arm.增量 > 0).all()
        available.append(
            [j, normal.增量.min(), normal.回撤变化.max(), arm.增量.min(), int(keep), int(robust)]
        )
    files = {}
    for frame, key in [
        (scores, "annual"),
        (pd.DataFrame(parts, columns=fields[:5] + ["月", "净收益变化"]), "monthly"),
        (
            pd.DataFrame(
                available,
                columns=["版本", "最小增量", "最大回撤变化", "含压力最小增量", "常规通过", "压力通过"],
            ),
            "conclusions",
        ),
    ]:
        f = STORE / (key + ".csv")
        frame.to_csv(f, encoding="utf-8-sig", index=False, float_format="%.9f", lineterminator="\n")
        files[f.name] = digest(f)
    frozen(
        STORE / "conclusion.json",
        dict(
            archives={f"{j}-{y}-{o}": digest(STORE / f"{j}-{y}-{o}/verified.json") for y, o, j in all_ids},
            files=files,
        ),
    )
    print(available)


if __name__ == "__main__":
    run()
