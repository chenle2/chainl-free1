from __future__ import annotations
import math
from pathlib import Path
import pandas as pd
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.live_table import write
from family_review import ROOT, SOURCE, CASES, matches

POLICY = "9360393c1040030ca24faac9de3650a349065e2926c511924ebf0edc88eb516a"
DIR = ROOT / "missing-position-exit"
TREND = (2023, 2024, 2025, 2026)
CATEGORIES = (*CASES, (2022, 0))
PRIMARY = "relative-ratio-buffer"
INDEX = ["启动", "延迟", "中断小时", "版本"]


def baseline(y, o, tier, x, net):
    seen = 0
    for delay in sorted(set(x.延迟)):
        if y == 2022:
            key = ROOT / "stress-2022/sizing"
            columns = pd.read_csv(key / "accounts.csv")
            a = columns[
                (columns.策略 == PRIMARY)
                & (columns.资金上限 == 5000)
                & (columns.延迟 == delay)
                & (columns.情景 == tier)
            ]
            with np.load(key / "roll.npz", allow_pickle=False) as f:
                ref = f["net"][a.sort_values("启动").index]
        else:
            key = ROOT / f"capacity-check/{tier}-{delay}"
            columns = pd.read_csv(key / "accounts.csv")
            a = columns[
                (columns.策略 == PRIMARY)
                & (columns.年 == y)
                & (columns.剔除LAB == o)
                & (columns.本金 == 10000)
                & (columns.上限 == 5000)
                & (columns.跨年 == 0)
            ]
            with np.load(key / "hours.npz", allow_pickle=False) as f:
                data, idx = f["values"], f["offsets"]
                ref = np.stack([data[idx[i] : idx[i + 1]] for i in a.sort_values("起点").index])
        records = x[(x.中断小时 == 0) & (x.延迟 == delay) & (x.版本 == 0)].sort_values("启动")
        assert len(records) == len(a) == 6
        matches(ref, net[records.index])
        seen += len(a)
    return seen


def readback(y, o, tier):
    f = DIR / f"{tier}-{y}-{o}"
    receipt = f / "manifest.json"
    data = read(receipt)
    assert data["plan"] == POLICY and digest(SOURCE / "interrupted_inputs.py") == data["source"]
    assert all(digest(f / name) == h for name, h in data["files"].items())
    a = pd.read_csv(f / "roll.csv")
    m = pd.read_csv(f / "pieces.csv")
    gaps = pd.read_csv(f / "lost.csv")
    assert len(a) == data["completed"] and len(gaps) == data["failed"]
    assert not a.duplicated(INDEX).any() and not m.duplicated(INDEX + ["月份"]).any()
    assert len(a) * 12 == len(m) and (a.年 == y).all() and (a.剔除LAB == o).all() and (a.情景 == tier).all()
    assert len(a) + len(gaps) == (18 if tier == "regular" else 12) * 3 * (1 if y == 2022 else 4)
    with np.load(f / "ledger.npz", allow_pickle=False) as p:
        net = p["pnl"]
    assert net.shape == (len(a), int(a.小时.iloc[0])) and np.isfinite(net).all()
    matches(net.sum(1), a.净收益)
    matches(net.mean(1), a.每小时)
    matches(net.min(1), a.最差小时)
    matches(net.reshape(len(a), -1, 24).sum(2).min(1), a.最差日)
    value = 10000.0 + np.c_[np.zeros(len(a)), net.cumsum(1)]
    matches(100 * (1.0 - value / np.maximum.accumulate(value, 1)).max(1), a.最大回撤)
    assert value.min() > 0
    matches(a.净收益, a.缺数期间净收益 + a.有数据及等待期间净收益)
    for col in (
        "净收益",
        "成本",
        "成交数",
        "计划缺数",
        "持仓缺数",
        "发出清仓",
        "缺数时长",
        "缺数持仓小时",
        "仓位未清",
        "缺数期间净收益",
    ):
        matches(a[col], m.groupby(INDEX)[col].sum().reindex(a.set_index(INDEX).index))
    return a, m, gaps, baseline(y, o, tier, a, net), digest(receipt)


def annual_frame(y, omit, tier):
    a, monthly, gaps, checked, signature = readback(y, omit, tier)
    summaries = []
    dates = []
    for span in (0,) if y == 2022 else (0, 6, 24, 48):
        hold = a[(a.中断小时 == span) & (a.版本 == 0)].sort_values(["启动", "延迟"])
        actual = a[(a.中断小时 == 0) & (a.版本 == 0)].sort_values(["启动", "延迟"])
        for version in range(3):
            now = a[(a.中断小时 == span) & (a.版本 == version)].sort_values(["启动", "延迟"])
            if not len(hold) == len(now) == len(actual):
                continue
            assert np.array_equal(now[["启动", "延迟"]].values, hold[["启动", "延迟"]].values)
            matches(now.缺数时长, hold.缺数时长)
            hours = int(now.小时.iloc[0])
            delta = now.每小时.to_numpy() - hold.每小时.to_numpy()
            total = (now.缺数期间净收益.mean() - hold.缺数期间净收益.mean()) / hours
            rest = (now.有数据及等待期间净收益.mean() - hold.有数据及等待期间净收益.mean()) / hours
            assert abs(total + rest - delta.mean()) < 1.0e-6
            heads = [y, omit, tier, span, version, now.方案.iloc[0]]
            summaries.append(
                [
                    *heads,
                    len(now),
                    hours,
                    now.每小时.mean(),
                    delta.mean(),
                    now.每小时.mean() - actual.每小时.mean(),
                    total,
                    rest,
                    (delta > 1.0e-7).sum(),
                    now.最大回撤.max(),
                    now.最大回撤.max() - hold.最大回撤.max(),
                    now.最差日.min(),
                    now.最差日.min() - hold.最差日.min(),
                    now.成本.mean() / hours,
                    (now.成本.mean() - hold.成本.mean()) / hours,
                    now.缺数时长.mean(),
                    now.缺数持仓小时.mean(),
                    now.发出清仓.mean(),
                    now.仓位未清.sum(),
                    now.未成交.sum(),
                    now.部分.sum(),
                ]
            )
            sub = monthly[(monthly.中断小时 == span) & (monthly.版本 == version)]
            base = monthly[(monthly.中断小时 == span) & (monthly.版本 == 0)].groupby("月份").净收益.mean()
            for month, item in sub.groupby("月份"):
                dates.append(
                    [
                        *heads,
                        month,
                        item.净收益.mean(),
                        item.净收益.mean() - base.loc[month],
                        item.缺数时长.mean(),
                        item.缺数持仓小时.mean(),
                        item.发出清仓.mean(),
                    ]
                )
    return summaries, dates, gaps.values.tolist(), checked, signature


def store(label, columns, items):
    lines = columns.split()
    assert all(len(row) == len(lines) for row in items)

    def rounded(v):
        if isinstance(v, (float, np.floating)):
            assert math.isfinite(v)
            return round(float(v), 8) or 0.0
        return v

    file = DIR / (label + ".csv")
    write(file, lines, [[rounded(x) for x in row] for row in items])
    return file.name, digest(file)


def main():
    assert digest(ROOT / "missing-position-exit.json") == POLICY
    collected = []
    months = []
    gaps = []
    checked = 0
    references = {}
    for tier in ("regular", "pressure"):
        for y, o in CATEGORIES:
            s, dates, missing, seen, ref = annual_frame(y, o, tier)
            collected.extend(s)
            months.extend(dates)
            gaps.extend(missing)
            checked += seen
            references[f"{tier}-{y}-{o}"] = ref
    year = "年 剔除LAB 情景 小时中断 版本 方案 路径 小时 每小时 增量 较原始行情 缺失期增量 其他期增量 改善路径 最大回撤 回撤增加 最差日 最差日改善 成本每小时 成本新增 缺数小时 继续持仓小时 清仓次数 未清仓 未成交数 部分成交数"
    frame = pd.DataFrame(collected, columns=year.split())
    group = frame[(frame.剔除LAB == 0) & frame.年.isin(TREND)]
    table = []
    for labels, v in group.groupby(["情景", "小时中断", "版本", "方案"]):
        if len(v) != 4:
            continue
        subset = group[(group.情景 == labels[0]) & (group.小时中断 == labels[1])]
        base = subset[subset.版本 == 0]
        first = subset[subset.版本 == 1]
        if len(base) != 4 or len(first) != 4:
            continue

        def rate(source):
            return np.average(source.每小时, weights=source.小时)

        def avg(k):
            return np.average(v[k], weights=v.小时)

        increase = rate(v) - rate(base)
        draw = v.最大回撤.max() - base.最大回撤.max()
        day = v.最差日.min() - base.最差日.min()
        condition = increase >= -1.0e-8 and draw < -1.0e-8 and day > 1.0e-8
        table.append(
            [
                *labels,
                rate(v),
                increase,
                rate(v) - rate(first),
                avg("缺失期增量"),
                avg("其他期增量"),
                v.最大回撤.max(),
                draw,
                v.最差日.min(),
                day,
                avg("成本新增"),
                (v.增量 > 1.0e-8).sum(),
                int(condition),
            ]
        )
    main_test = [r for r in table if r[1] in (24, 48) and r[2] == 2]
    passed = bool(not gaps and len(main_test) == 4 and all(r[-1] for r in main_test))
    outputs = dict(
        [
            store("annual", year, collected),
            store(
                "months",
                "年 剔除LAB 情景 小时中断 版本 方案 月份 净收益 增量 缺数小时 持仓小时 清仓次数",
                months,
            ),
            store(
                "summary",
                "情景 小时中断 版本 方案 每小时 对维持增量 对首次清仓增量 缺数期增量 其他期增量 最差回撤 回撤增加 最差日 最差日改善 新增成本每小时 改善年 通过",
                table,
            ),
            store("errors", "年 剔除LAB 情景 启动 延迟 中断小时 版本 方案 原因", gaps),
        ]
    )
    assert checked == 180
    frozen(
        DIR / "results.json",
        dict(
            plan=POLICY,
            script=digest(Path(__file__)),
            sources=references,
            control=checked,
            feasible=passed,
            missing=len(gaps),
            outputs=outputs,
        ),
    )
    print("汇总", len(collected), len(months), len(gaps), passed)
    print([[r[0], r[1], r[2], round(r[5], 5), round(r[10], 3), round(r[12], 2)] for r in main_test])
    print([[r[2], r[5], round(r[8], 5), round(r[14], 3)] for r in collected if r[0] == 2022])


if __name__ == "__main__":
    main()
