from __future__ import annotations
import csv
import json
import math
from itertools import product
from .comparable_replay import HOURS, LAGS, checked, finite

STRIDES = {
    "positions-6h": 6,
    "positions-12h": 12,
    "positions-24h": 24,
    "relative-ratio-buffer": 6,
    "global-accounts": 6,
    "global-accounts-buffer": 6,
}
RATIO_TESTS = ((2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1))
MIX_NAMES = (
    "原配置",
    "只改选币",
    "选币和参照",
    "选币变化减半",
    "选币和参照变化减半",
    "选币变化保留三分之一",
    "选币和参照变化保留三分之一",
    "反弹时选币变化减半",
    "反弹时选币和参照变化减半",
)


def selection(row):
    year, omit, lag = int(row["年"]), int(row["排除LAB"]), int(row["延迟"])
    name = row["标识"]
    stride, hours = int(row["周期"]), int(row["小时"])
    if (
        STRIDES.get(name) != stride
        or HOURS.get(year) != hours
        or (year, omit) not in RATIO_TESTS
        or lag not in (-1, *LAGS)
    ):
        raise ValueError("持仓信号与交易区间不一致")
    count, positive, months = int(row["组合数"]), int(row["盈利组合"]), int(row["盈利月"])
    if count != stride * (3 if lag == -1 else 1) or not 0 <= positive <= count or not 0 <= months <= 12:
        raise ValueError("持仓信号的起点或盈利期计数异常")
    symbol = row["主要合约"]
    if not symbol.isalnum() or not symbol.endswith("USDT") or (omit and symbol == "LABUSDT"):
        raise ValueError("主要合约未通过检查")
    rate, low, high = map(finite, (row["每小时"], row["最低"], row["最高"]))
    dd, worst = map(finite, (row["平均回撤"], row["最差回撤"]))
    removed, profit = map(finite, (row["扣首项每小时"], row["首项净收益"]))
    if (
        not low <= rate <= high
        or not 0 <= dd <= worst <= 100
        or abs(rate - removed - profit / hours) > 2.0e-8
    ):
        raise ValueError("持仓信号收益与合约贡献无法核对")
    held, placed = int(row["暂缓批次"]), int(row["有效调仓"])
    if min(held, placed) < 0 or held + placed != hours * (3 if lag == -1 else 1):
        raise ValueError("持仓调仓批次未覆盖全部小时")
    return dict(
        year=year,
        excluded=omit,
        lag=lag,
        id=name,
        name=row["策略"],
        stride=stride,
        hours=hours,
        count=count,
        positive=positive,
        months=months,
        rate=rate,
        low=low,
        high=high,
        dd=dd,
        worst=worst,
        day=finite(row["最差日"]),
        debit=finite(row["交易成本每小时"]),
        funding=finite(row["资金费每小时"]),
        exposure=finite(row["平均敞口"]),
        turnover=finite(row["每小时调仓额"]),
        blocked=held,
        placed=placed,
        leader=symbol,
        profit=profit,
        stripped=removed,
        trimmed=finite(row["去掉最佳三日每小时"]),
    )


def rankings(folder):
    root = folder / "ranking-pace"
    proof = json.loads((root / "evaluation.json").read_text())
    checked(root / "evaluation.csv", proof["summary"])
    checked(root / "assets.csv", proof["assets"])
    checked(folder / "ranking-pace.json", proof["criteria"])
    checked(folder.parents[1] / "different_intervals.py", proof["method"])
    for yr, omit in RATIO_TESTS:
        tag = str(yr) + ("-no-lab" if omit else "")
        checked(root / tag / "proof.json", proof["inputs"][tag])
    with (root / "evaluation.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [selection(v) for v in csv.DictReader(f)]
    keyed = {(r["year"], r["excluded"], r["id"], r["lag"]): r for r in rows}
    expected = {(y, o, n, d) for y, o in RATIO_TESTS for n, d in product(STRIDES, (-1, *LAGS))}
    if len(rows) != len(expected) or set(keyed) != expected:
        raise ValueError("缺少持仓信号起点对照")
    for y, o, n, d in expected:
        if d != -1:
            continue
        group = keyed[y, o, n, d]
        trials = [keyed[y, o, n, x] for x in LAGS]
        if any(
            abs(group[field] - math.fsum(r[field] for r in trials) / 3) > 2.0e-8
            for field in ("rate", "dd", "debit", "funding")
        ) or any(sum(r[k] for r in trials) != group[k] for k in ("positive", "placed", "blocked")):
            raise ValueError("各个延迟下的回放与汇总不一致")
    return dict(digest=proof["summary"], rows=rows)


def mixed(folder, reference):
    root = folder / "change-limit"
    setup = json.loads((root / "conclusion.json").read_text())
    for f in ("annual.csv", "monthly.csv", "conclusions.csv"):
        checked(root / f, setup["files"][f])
    for y, o in RATIO_TESTS:
        for kind in ("regular", "pressure"):
            tag = f"{kind}-{y}-{o}"
            checked(root / tag / "verified.json", setup["archives"][tag])
    with (root / "conclusions.csv").open(encoding="utf-8-sig") as f:
        acceptance = {int(r["版本"]): int(r["压力通过"]) for r in csv.DictReader(f)}
    out = []
    baseline = {(r["year"], r["excluded"], r["mode"]): r for r in reference if r["arm"] == 0}
    with (root / "annual.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            year, omit, mode, arm = int(r["年"]), int(r["排除LAB"]), r["条件"], int(r["版本"])
            control = baseline[year, omit, mode]
            count = int(r["组合数"])
            gain, dd, rate, risk = map(finite, (r["增量"], r["回撤变化"], r["每小时"], r["平均回撤"]))
            if (
                count != control["count"]
                or abs(rate - control["rate"] - gain) > 1.0e-7
                or abs(risk - control["dd"] - dd) > 1.0e-7
            ):
                raise ValueError("持仓调整的对照与原始配置不符")
            out.append(
                dict(
                    year=year,
                    excluded=omit,
                    mode=mode,
                    arm=arm,
                    name=MIX_NAMES[arm],
                    count=count,
                    better=int(r["胜原版"]),
                    rate=rate,
                    change=gain,
                    dd=risk,
                    drift=dd,
                    day=finite(r["最差日"]),
                    admitted=bool(acceptance[arm]) if arm else None,
                )
            )
    if len(out) != len(baseline) * 9 or len(
        {(r["year"], r["excluded"], r["mode"], r["arm"]) for r in out}
    ) != len(out):
        raise ValueError("策略版本与市场样本配对不完整")
    for i in range(1, 9):
        assignments = [r for r in out if r["arm"] == i]
        qualifies = all(r["change"] > 0 and (r["mode"] != "常规" or r["drift"] <= 1.0) for r in assignments)
        if qualifies != bool(acceptance[i]):
            raise ValueError("候选筛选与回放不一致")
    return dict(digest=setup["files"]["annual.csv"], rows=out)
