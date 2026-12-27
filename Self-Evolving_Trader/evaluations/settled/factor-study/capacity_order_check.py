from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from family_review import ROOT, CASES, SOURCE, matches
from rebalance_report import bootstrap

KEY = "cdddfa6f45ac5b5494a66697a0cf7ecb32a3be3ab29c0a375139e97dda3c92c9"
HOME = ROOT / "capacity-sharing"
ORIGINAL = ROOT / "net-positions-budget"
COLS = ["启动", "延迟", "预算", "合并编号", "缺失编号"]
MONTH = ["启动", "预算", "合并编号", "缺失编号"]
METRICS = "方向贡献 选币贡献 仓位贡献 成本影响 资金费影响 退出准备影响".split()
CATEGORIES = [*CASES, (2022, 0)]


def sample(y, o, tier):
    item = f"{tier}-{y}-{o}"
    d = HOME / item
    old = ORIGINAL / item
    record = d / "verified.json"
    proof = read(record)
    assert proof["reference"] == digest(old / "manifest.json")
    assert proof["proof"] == KEY == digest(ROOT / "capacity-sharing.json")
    assert proof["program"] == digest(SOURCE / "partition_liquidity.py") and proof["base"] == digest(
        SOURCE / "shared_ledger.py"
    )
    assert all(digest(d / k) == v for k, v in proof["files"].items())
    assert all(digest(old / k) == v for k, v in read(old / "manifest.json")["files"].items())
    q = pd.read_csv(d / "scores.csv")
    missed = pd.read_csv(d / "failures.csv")
    baseline = pd.read_csv(d / "control.csv")
    by_month = pd.read_csv(d / "forecast.csv")
    n = 18 if tier == "regular" else 12
    assert not q.duplicated(COLS).any() and len(q) == proof["count"]
    assert len(missed) == proof["missed"] and len(missed) + len(q) == n * 18
    assert len(baseline) == n * 2 and baseline.净收益误差.abs().max() < 1.0e-6
    assert len(by_month) == 6 * 18 * 12 and not by_month.duplicated(MONTH + ["月份"]).any()
    assert (by_month.loc[by_month.合并编号 == 0, "发生偏离"] == 0).all()
    assert (by_month.沿用次数 <= by_month.缺失次数).all()
    assert (
        by_month.loc[by_month.缺失编号 > 0, "有效次数"] == by_month.loc[by_month.缺失编号 > 0, "计划次数"]
    ).all()
    restricted = by_month[by_month.缺失编号 == 0]
    matches(restricted.有效次数 + restricted.缺失次数, restricted.计划次数)
    with np.load(d / "times.npz", allow_pickle=False) as z:
        paths = z["ledger"]
    assert paths.shape == (len(q), int(q.总小时.iloc[0])) and np.isfinite(paths).all()
    matches(paths.sum(1), q.净收益)
    matches(paths.mean(1), q.每小时)
    matches(paths.min(1), q.最差小时)
    matches(paths.reshape(len(q), -1, 24).sum(2).min(1), q.最差日)
    matches(q[METRICS].sum(1), q.每小时)
    nav = np.c_[np.zeros(len(q)), paths.cumsum(1)] + 10000.0
    assert nav.min() > 0
    matches(100 * (1.0 - nav / np.maximum.accumulate(nav, 1)).max(1), q.最大回撤)
    q["最差三十日"] = (nav[:, 720:] - nav[:, :-720]).min(1)
    other = pd.read_csv(old / "table.csv")
    with np.load(old / "series.npz", allow_pickle=False) as z:
        control = z["net"]
    for cap, code in ((7500, 0), (3750, 4)):
        left = q[(q.合并编号 == 0) & (q.缺失编号 == 0) & (q.预算 == cap)].sort_values(["启动", "延迟"])
        right = other[other.版本 == code].sort_values(["起点", "延迟"])
        assert len(left) == len(right) == n
        matches(paths[left.index], control[right.index])
        matches(left.交易成本, right.交易成本)
        matches(left.成交数, right.成交数)
    recheck = (
        by_month.groupby(MONTH)[["发生偏离", "调整量", "抵消量", "缺失次数", "沿用次数"]].sum().reset_index()
    )
    q = q.merge(recheck, on=MONTH, sort=False, how="left", validate="many_to_one")
    matches(paths.mean(1), q.每小时)
    return q, paths, missed, digest(record)


def review(y, o, tier):
    sample_data, ledger, missing, proof = sample(y, o, tier)
    a = sample_data
    frames = {}
    name = {}
    rows = []
    monthly = []
    comparisons = []
    n = 18 if tier == "regular" else 12
    months = pd.date_range(f"{y}-01-01", periods=ledger.shape[1], freq="h").month
    for (amount, mode, rule), group in a.groupby(["预算", "合并编号", "缺失编号"]):
        sub = group.sort_values(["启动", "延迟"])
        if len(sub) != n:
            continue
        assert (sub.合并编号 == mode).all() and (sub.缺失编号 == rule).all()
        key = (amount, mode, rule)
        frame = ledger[sub.index]
        frames[key] = frame.mean(0)
        prefix = [y, o, tier, amount, mode, rule, sub.合并顺序.iloc[0], sub.信号处理.iloc[0]]
        name[key] = sub
        rows.append(
            [
                *prefix,
                len(frame),
                frame.shape[1],
                frame.mean(),
                sub.每小时.min(),
                sub.每小时.max(),
                sub.最大回撤.mean(),
                sub.最大回撤.max(),
                sub.最差日.min(),
                sub.最差三十日.min(),
                sub.最差小时.min(),
                sub.平均持仓.mean(),
                sub.交易成本.mean() / frame.shape[1],
                sub.资金费净支出.mean() / frame.shape[1],
                sub.发生偏离.mean(),
                sub.调整量.mean(),
                sub.抵消量.mean(),
                sub.成交数.mean(),
                sub.未成交.sum(),
                sub.部分.sum(),
                sub.缺失次数.mean(),
                sub.沿用次数.mean(),
                *sub[METRICS].mean().values,
            ]
        )
        for m in range(1, 13):
            values = frame[:, months == m]
            monthly.append([*prefix, m, values.shape[1], values.mean()])
    for (size, relative, rule), sub in name.items():
        option = size, relative, rule
        for kind, counter in (
            ("比例", (size, 1, rule)),
            ("统一", (size, 0, rule)),
            ("缺失", (size, relative, 0)),
        ):
            if option == counter or counter not in name:
                continue
            other = name[counter]
            assert np.array_equal(sub[COLS[:2]].values, other[COLS[:2]].values)
            d = frames[option] - frames[counter]
            by_id = ledger[sub.index] - ledger[other.index]
            effect = sub[METRICS].mean() - other[METRICS].mean()
            matches(effect.sum(), d.mean())
            comparisons.append(
                [
                    y,
                    o,
                    tier,
                    size,
                    relative,
                    rule,
                    kind,
                    d.mean(),
                    int((by_id.sum(1) > 1.0e-6).sum()),
                    n,
                    sub.最大回撤.max() - other.最大回撤.max(),
                    sub.最差日.min() - other.最差日.min(),
                    float(effect.iloc[:3].sum()),
                    *effect.iloc[3:].values,
                ]
            )
    return rows, monthly, comparisons, frames, missing.values.tolist(), proof


def save(label, cols, records):
    header = cols.split()

    def clean(v):
        if isinstance(v, (float, np.floating)):
            assert math.isfinite(v)
            return round(float(v), 9) or 0.0
        return v

    assert all(len(r) == len(header) for r in records), (label, len(header), len(records[0]))
    file = HOME / (label + ".csv")
    write(file, header, [[clean(v) for v in r] for r in records])
    return file.name, digest(file)


def main():
    refs = {}
    aggregate = {}
    examples = []
    months = []
    history = []
    lost = []
    summary = []
    review_codes = []
    for y, o in CATEGORIES:
        for tier in ("regular", "pressure"):
            scores, monthly, cases, series, gaps, key = review(y, o, tier)
            refs[f"{tier}-{y}-{o}"] = key
            examples.extend(scores)
            months.extend(monthly)
            history.extend(cases)
            aggregate[y, o, tier] = series
            lost.extend(gaps)
    fields = "年 递补 情景 预算 合并编号 缺失编号 合并顺序 信号处理"
    headline = (
        fields
        + " 路径 时长 每小时 最低路径 最高路径 平均回撤 最差回撤 最差日 最差三十日 最差小时 平均持仓额 成本每小时 资金费净支出每小时 偏离次数 目标调整额 抵消金额 成交笔数 未成交 部分 缺失次数 沿用次数 "
        + " ".join(METRICS)
    )
    group = pd.DataFrame(examples, columns=headline.split())
    for (tier, size, mode, missing), v in group.groupby(["情景", "预算", "合并编号", "缺失编号"]):
        core = v[(v.年 >= 2023) & (v.递补 == 0)].sort_values("年")
        if len(core) != 4:
            continue
        index = size, mode, missing
        if index not in aggregate[2022, 0, tier] or index not in aggregate[2026, 1, tier]:
            continue

        def avg(k):
            return np.average(core[k], weights=core.时长)

        compared = [
            np.vstack(
                [
                    aggregate[y, 0, tier][(size, 0, missing)],
                    aggregate[y, 0, tier][(size, 1, missing)],
                    aggregate[y, 0, tier][(size, 2, missing)],
                ]
            )
            for y in range(2023, 2027)
        ]
        positive = [x[0] - x[1] for x in compared]
        diff = [np.vstack([np.zeros(len(moves) // 24), moves.reshape(-1, 24).sum(1)]) for moves in positive]
        measure = bootstrap(diff, 28)[1]
        by_year = [p.mean() for p in positive]
        gap = max(
            group[
                (group.情景 == tier)
                & (group.预算 == size)
                & (group.缺失编号 == missing)
                & (group.年 == y)
                & (group.递补 == 0)
            ]
            .set_index("合并编号")
            .最差回撤.pipe(lambda z: z[0] - z[1])
            for y in range(2023, 2027)
        )
        replacement = aggregate[2026, 1, tier]
        removed = replacement[(size, 0, missing)].mean() - replacement[(size, 1, missing)].mean()
        direct = aggregate[2022, 0, tier][index].mean()
        summary.append(
            [
                tier,
                size,
                mode,
                missing,
                core.合并顺序.iloc[0],
                core.信号处理.iloc[0],
                avg("每小时"),
                core.每小时.min(),
                core.最差回撤.max(),
                core.最差日.min(),
                core.最差三十日.min(),
                avg("成本每小时"),
                avg("平均持仓额"),
                replacement[index].mean(),
                direct,
            ]
        )
        if mode == 0:
            passing = bool(
                measure[0] > 1.0e-8
                and sum(x > 1.0e-8 for x in by_year) >= 3
                and removed > 1.0e-8
                and gap <= 1.0
                and not lost
            )
            review_codes.append(
                [
                    tier,
                    size,
                    missing,
                    measure[0],
                    sum(x > 1.0e-8 for x in by_year),
                    removed,
                    gap,
                    measure[1],
                    measure[2],
                    int(passing),
                ]
            )
    outputs = dict(
        [
            save("annual", headline, examples),
            save("monthly", fields + " 月 小时 每小时", months),
            save(
                "comparison",
                "年 递补 情景 预算 合并编号 缺失编号 对照 增量 改善数 路径 回撤增加 最差日变化 行情变化 成本 资金费 退出",
                history,
            ),
            save(
                "total",
                "情景 预算 合并编号 缺失编号 合并顺序 信号处理 每小时 最低年度 最差回撤 最差日 最差三十日 成本每小时 平均持仓额 递补收益 2022年每小时",
                summary,
            ),
            save(
                "gates",
                "情景 预算 缺失编号 先抵消相对预留增量 改善年 递补增量 最大年度回撤增加 下限 上限 通过",
                review_codes,
            ),
            save("failures", "年 递补 情景 启动 延迟 预算 合并编号 缺失编号 合并顺序 信号处理 问题", lost),
        ]
    )
    primary = [r for r in review_codes if r[2] == 0]
    accepted = bool(len(primary) == 4 and all(v[-1] for v in primary))
    frozen(
        HOME / "review.json",
        dict(
            plan=KEY,
            references=refs,
            code=digest(Path(__file__)),
            files=outputs,
            criteria=accepted,
            failed=len(lost),
        ),
    )
    print("复核", len(examples), len(months), len(lost), accepted)
    for row in primary:
        print(row)


if __name__ == "__main__":
    main()
