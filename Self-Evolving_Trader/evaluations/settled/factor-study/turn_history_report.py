from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from family_review import ROOT, SOURCE, CASES, validated, matches
from rebalance_report import bootstrap

OUT = ROOT / "turn-activity"
PROOF = "abd2117655c9cd938e68de3ccb0d52df8d1b8861294123b5c2380a3882e17492"
IDS = ("ridge-short", "regime-half", "relative-ratio-buffer")
TERMS = ["方向", "选币", "仓位", "成本影响", "资金费影响", "平仓准备影响"]
INDEX = ["策略", "起点", "延迟", "版本"]
PAIR = INDEX[:3] + ["时间"]


def check(y, o, tier):
    f = OUT / f"{tier}-{y}-{o}"
    receipt = read(f / "verified.json")
    assert receipt["plan"] == PROOF and receipt["source"] == digest(ROOT / f"strategy-routing/{y}-{o}.json")
    assert receipt["code"] == digest(SOURCE / "turn_impact.py") and receipt["engine"] == digest(
        SOURCE / "turn_engine.py"
    )
    assert all(digest(f / k) == v for k, v in receipt["files"].items())
    a = pd.read_csv(f / "accounts.csv")
    c = pd.read_csv(f / "assets.csv")
    e = pd.read_csv(f / "events.csv")
    fail = pd.read_csv(f / "failed.csv")
    b = pd.read_csv(f / "base.csv")
    total = 18 * 6 * (3 if tier == "regular" else 2)
    assert len(a) + len(fail) == total == len(b) * 6 and receipt["lost"] == len(fail)
    assert (a.年 == y).all() and (a.剔除LAB == o).all() and (a.情景 == tier).all()
    assert not a.duplicated(INDEX).any() and not e.duplicated(INDEX + ["时间"]).any()
    assert (b.最大收益差.abs() < 1.0e-6).all() and (b.成本差.abs() < 1.0e-6).all()
    with np.load(f / "net.npz", allow_pickle=False) as z:
        pnl = z["pnl"]
    h = {2023: 8760, 2024: 8784, 2025: 8760, 2026: 8592}[y]
    assert pnl.shape == (len(a), h) and np.isfinite(pnl).all()
    matches(pnl.sum(1), a.净收益)
    matches(pnl.mean(1), a.每小时)
    matches(pnl.min(1), a.最差小时)
    matches(pnl.reshape(len(a), -1, 24).sum(2).min(1), a.最差日)
    matches(a[TERMS].sum(1), a.每小时)
    matches(c.groupby(INDEX).净收益.sum().reindex(a.set_index(INDEX).index), a.净收益)
    capital = 10000 + np.column_stack((np.zeros(len(a)), pnl.cumsum(1)))
    assert capital.min() > 0
    matches(100 * (1 - capital / np.maximum.accumulate(capital, axis=1)).max(1), a.最大回撤)
    grouped = e.groupby(INDEX)
    key = a.set_index(INDEX).index
    matches(grouped.size().reindex(key, fill_value=0), a.动作次数)
    matches(grouped.实际额.sum().reindex(key, fill_value=0), a.实际减仓额)
    matches(grouped.目标额.sum().reindex(key, fill_value=0), a.目标减仓额)
    assert (e.时钟[e.版本 != 5] == 5).all() and (e.实际额[e.版本 == 0] == 0).all()
    assert (e.收涨数 >= 12).all() and (e.主动买多合约数[e.版本 != 4] >= 12).all()
    matches(e.新净仓位 - e.原净仓位, e.实际额)
    checked = 0
    for role in (tier, "direct"):
        rows, _, original, failed, version = validated(y, o, role)
        assert failed.empty
        sample = rows[(rows.费用 == tier) & (rows.复投 == 0) & (rows.启动 < 6) & rows.策略.isin(IDS)]
        for i, r in sample.iterrows():
            hit = a.index[(a.起点 == r.启动) & (a.策略 == r.策略) & (a.延迟 == r.延迟秒) & (a.版本 == 0)]
            assert len(hit) == 1
            j = hit[0]
            matches(pnl[j], original[i])
            assert abs(a.交易成本[j] - r.综合交易成本) < 1.0e-6 and a.成交数[j] == r.成交笔数
            checked += 1
    assert checked == len(b)
    return a, e, pnl, fail, digest(f / "verified.json")


def audit_events(e, uid):
    events = e[(e.策略 == uid) & e.版本.isin([1, 2])].copy()
    one = events[events.版本 == 1].set_index(PAIR)
    two = events[events.版本 == 2].set_index(PAIR)
    live = pd.DataFrame(dict(target=one.目标额, actual=one.实际额, control=two.实际额, aim=two.目标额))
    same = one.合约.reindex(live.index) == two.合约.reindex(live.index)
    fair = (
        live.notna().all(axis=1)
        & same
        & (live.actual > 0)
        & (abs(live.control - live.target) <= live.target * 0.01)
    )
    lens = one.reset_index()
    independent = len(lens[["时间"]].drop_duplicates())
    return [len(live), int(fair.sum()), independent, float(live.actual.sum()), float(live.control.sum())]


def compare(y, o, tier):
    a, e, pnl, fail, source = check(y, o, tier)
    columns = pd.date_range(f"{y}-01-01", periods=pnl.shape[1], freq="h")
    records = []
    periods = []
    shared = {}
    terms = []
    for uid in IDS:
        conditions = a[a.策略 == uid]
        baseline = conditions[conditions.版本 == 0].sort_values(["起点", "延迟"])
        reference = pnl[baseline.index]
        reference_draw = baseline.最大回撤.to_numpy()
        assert len(baseline) == (18 if tier == "regular" else 12)
        terms.append([y, o, tier, uid, *audit_events(e, uid)])
        all_paths = {}
        for v in range(6):
            actual = conditions[conditions.版本 == v].sort_values(["起点", "延迟"])
            if len(actual) != len(baseline):
                continue
            assert np.array_equal(actual[["起点", "延迟"]].values, baseline[["起点", "延迟"]].values)
            all_paths[v] = pnl[actual.index]
        if 2 not in all_paths:
            continue
        for v, x in all_paths.items():
            active = conditions[conditions.版本 == v].sort_values(["起点", "延迟"])
            name = active.方案.iloc[0]
            delta = x - reference
            gap = x - all_paths[2]
            hour = delta.mean(0)
            visible = hour.reshape(-1, 24).sum(1)
            shared[uid, v] = [visible, gap.mean(0).reshape(-1, 24).sum(1)]
            saved = (np.minimum(x, 0) - np.minimum(reference, 0)).mean()
            missed = (np.maximum(reference, 0) - np.maximum(x, 0)).mean()
            assert abs(saved - missed - delta.mean()) < 1.0e-7
            dd = active.最大回撤.to_numpy()
            records.append(
                [
                    y,
                    o,
                    tier,
                    uid,
                    v,
                    name,
                    x.shape[1],
                    len(x),
                    x.mean(),
                    delta.mean(),
                    gap.mean(),
                    int((delta.mean(1) > 0).sum()),
                    dd.mean(),
                    (dd - reference_draw).mean(),
                    dd.max(),
                    active.最差日.min(),
                    saved,
                    missed,
                    (active.交易成本.mean() - baseline.交易成本.mean()) / x.shape[1],
                    active.有调整次数.mean(),
                    active.未成交.sum(),
                    active.部分.sum(),
                    *(active[TERMS].mean() - baseline[TERMS].mean()).values,
                ]
            )
            for m in range(1, 13):
                ix = columns.month == m
                periods.append(
                    [
                        y,
                        o,
                        tier,
                        uid,
                        v,
                        name,
                        m,
                        int(ix.sum()),
                        x[:, ix].mean(),
                        delta[:, ix].mean(),
                        gap[:, ix].mean(),
                    ]
                )
    return records, periods, shared, terms, fail.values.tolist(), source


def render(name, labels, rows):
    header = labels.split()
    assert all(len(r) == len(header) for r in rows), (name, len(header), len(rows[0]))

    def rounded(v):
        if isinstance(v, (float, np.floating)):
            assert math.isfinite(v)
            z = round(float(v), 8)
            return z if z else 0.0
        return v

    f = OUT / (name + ".csv")
    write(f, header, [[rounded(z) for z in row] for row in rows])
    return digest(f)


def main():
    assert digest(ROOT / "turn-activity.json") == PROOF
    versions = {}
    book = []
    monthly = []
    grouped = {}
    events = []
    failed = []
    for y, o in CASES:
        for tier in ("regular", "pressure"):
            assets, months, paths, counts, errors, evidence = compare(y, o, tier)
            versions[f"{tier}-{y}-{o}"] = evidence
            book.extend(assets)
            monthly.extend(months)
            events.extend(counts)
            failed.extend(errors)
            grouped[y, o, tier] = paths
    annual = "年 剔除LAB 情景 策略 版本 方案 小时 路径 每小时 相对原方案 相对分散 改善路径 平均回撤 回撤增量 最差回撤 最差日 减少亏损 错失盈利 成本增加 每条路径调仓 未成交 部分 方向 选币 仓位 成本影响 资金费影响 平仓准备影响"
    checks = {}
    checks["annual.csv"] = render("annual", annual, book)
    checks["months.csv"] = render(
        "months", "年 剔除LAB 情景 策略 版本 方案 月 小时 每小时 相对原方案 相对分散", monthly
    )
    checks["events.csv"] = render(
        "events", "年 剔除LAB 情景 策略 共同或单方触发数 可比数量 触发时刻数 指定减仓额 分散减仓额", events
    )
    checks["errors.csv"] = render("errors", "年 剔除LAB 情景 策略 起点 延迟 版本 方案 原因", failed)
    indexed = pd.DataFrame(book, columns=annual.split())
    summary = []
    judgments = []
    for uid in IDS:
        verdict = True
        for tier in ("regular", "pressure"):
            bag = indexed[(indexed.策略 == uid) & (indexed.情景 == tier)]
            active = bag[bag.剔除LAB == 0]
            years = sorted(set(active.年))
            assert years == [2023, 2024, 2025, 2026]
            valid = [c for c in range(6) if all((uid, c) in grouped[y, 0, tier] for y in years)]
            if not {0, 1, 2}.issubset(valid):
                verdict = False
                continue
            blocks = [
                np.vstack([grouped[y, 0, tier][uid, c][i] for c in valid for i in (0, 1)]) for y in years
            ]
            samples = bootstrap(blocks, 28)
            for i, v in enumerate(valid):
                a = active[active.版本 == v]
                other = bag[(bag.版本 == v) & (bag.剔除LAB == 1)]

                def avg(col):
                    return np.average(a[col], weights=a.小时)

                plus = avg("相对原方案")
                vs = avg("相对分散")
                assert abs(plus - samples[i * 2][0]) < 1.0e-7 and abs(vs - samples[i * 2 + 1][0]) < 1.0e-7
                annual_win = int((a.相对原方案 > 1.0e-8).sum())
                paired_win = int((a.相对分散 > 1.0e-8).sum())
                plus_other = float(other.相对原方案.iloc[0]) if len(other) else None
                vs_other = float(other.相对分散.iloc[0]) if len(other) else None
                harm = a.回撤增量.max()
                if v == 1:
                    verdict = (
                        verdict
                        and not failed
                        and plus > 0
                        and vs > 0
                        and min(annual_win, paired_win) >= 3
                        and len(other) == 1
                        and plus_other > 0
                        and vs_other > 0
                        and max(harm, float(other.回撤增量.iloc[0])) <= 1.0
                    )
                summary.append(
                    [
                        tier,
                        uid,
                        v,
                        a.方案.iloc[0],
                        avg("每小时"),
                        plus,
                        vs,
                        annual_win,
                        paired_win,
                        a.平均回撤.mean(),
                        harm,
                        a.最差日.min(),
                        avg("减少亏损"),
                        avg("错失盈利"),
                        avg("成本增加"),
                        plus_other,
                        vs_other,
                        *samples[i * 2][1:],
                        *samples[i * 2 + 1][1:],
                    ]
                )
        judgments.append([uid, "主要" if uid == IDS[0] else "辅助", int(bool(verdict))])
    checks["summary.csv"] = render(
        "summary",
        "情景 策略 版本 方案 每小时 相对原方案 相对分散 改善年度 优于分散年度 平均回撤 最大回撤增量 最差日 减少亏损 错失盈利 成本增加 递补相对原方案 递补相对分散 原方案区间下限 原方案区间上限 原方案同时下限 分散区间下限 分散区间上限 分散同时下限",
        summary,
    )
    checks["criteria.csv"] = render("criteria", "策略 类别 通过", judgments)
    frozen(
        OUT / "manifest.json",
        dict(
            plan=PROOF,
            prior=versions,
            script=digest(Path(__file__)),
            summary=checks,
            paths=int(indexed.路径.sum()),
            failed=len(failed),
        ),
    )
    print("汇总", len(book), len(monthly), int(indexed.路径.sum()), len(failed), judgments)
    print([[v[0], v[1], round(v[4], 5), round(v[5], 5), round(v[6], 5)] for v in summary if v[2] == 1])


if __name__ == "__main__":
    main()
