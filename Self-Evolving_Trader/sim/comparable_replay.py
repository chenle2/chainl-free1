from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean

from .regime_observation import digest

HOURS = {2023: 8760, 2024: 8784, 2025: 8760, 2026: 8592}
LAGS = (0, 60, 180)
SIX = ("原配置", "空头入选复核", "持仓差异", "入选复核与持仓差异")
WEEK = ("按期调仓", "跳过本起点弱日", "跳过共同弱日", "共同弱日与持仓差异", "共同弱日与同向持仓差异")
BASES = {"relative": SIX, "adaptive": SIX, "schedule": WEEK}
ARMS = (
    "原配置",
    "分批选币",
    "多空比例",
    "选币和比例",
    "相对收益参照",
    "选币和参照",
    "比例和参照",
    "三个环节",
)
CONDITIONS = ("常规", "180", "600")
COLUMNS = "年 类型 排除LAB 仓位 方案 启动 延迟 小时 净收益 回撤 最差日 交易成本 资金费净支出 平均持仓 调仓额 未成交额 成交数 部分成交 未成交 到期 首位合约 贡献 盈利月 最低月 最高月".split()


@dataclass(frozen=True)
class Trial:
    net: float
    dd: float
    day: float
    debit: float
    funding: float
    exposure: float
    turnover: float
    residual: float
    orders: int
    partial: int
    missed: int
    expired: int
    top: str
    contribution: float
    profitable: int
    low: float
    high: float


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("交易复核含无效数值")
    return number


def checked(file, signature):
    if not file.is_file() or digest(file) != signature:
        raise ValueError(f"{file.name} 与回放记录不符")


def manifest(folder):
    receipt = json.loads((folder / "calibrated-four/trials.json").read_text())
    source = folder / "calibrated-four/trials.csv"
    checked(source, receipt["sha256"])
    checked(folder.parents[1] / "four_tables.py", receipt["source"])
    files = {
        "scheduled-exit.json",
        "repaired.json",
        "refit.json",
        "signal-adjusted.json",
        "support.json",
        "repair-policy.json",
        "weekday/revised.json",
        "fixed-2023.json",
        "midnight-2023.json",
        "check-2023.json",
        "refit-2023.json",
        "weekday/chronological.json",
    }
    for y in HOURS:
        label = "ordered" if y == 2026 else "chronological"
        week = "chronological" if y <= 2024 else "expanded"
        files.update([f"{label}-{y}/proof.json", f"weekday/week{y}-{week}.json"])
    if set(receipt["files"]) != files:
        raise ValueError("缺少历史行情复核来源")
    for name in sorted(files):
        checked(folder / name, receipt["files"][name])
    meta = json.loads((folder / "repaired.json").read_text())
    early = json.loads((folder / "fixed-2023.json").read_text())
    if early["criteria"] != receipt["files"]["check-2023.json"] or early["checks"] != 20 * HOURS[2023]:
        raise ValueError("早期行情评估不完整")
    repaired = {year: count for year, count, *_ in early["periods"]}
    quality = dict(
        checks=sum(x["hours"] for x in meta["months"].values()) + early["checks"],
        minute_edits=meta["minutes"] + early["changes"],
        hour_edits=meta["hours"] + repaired[2023],
        overlap=repaired[2024],
    )
    if (
        meta["issues"]
        or len(meta["months"]) + len(early["prices"]) != len(HOURS) * 12
        or quality != receipt["quality"]
        or meta["policy"] != receipt["files"]["repair-policy.json"]
    ):
        raise ValueError("行情复核不完整")
    return receipt, source


def grouped(path):
    result = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != COLUMNS:
            raise ValueError("交易复核字段不符")
        for r in reader:
            if len(r) != len(COLUMNS):
                raise ValueError("交易复核列数不符")
            y, kind = int(r[0]), r[1]
            exclude, capital, arm, phase, lag, hours = map(int, r[2:8])
            head = y, kind, exclude, capital, arm
            key = phase, lag
            if key in result[head] or hours != HOURS.get(y):
                raise ValueError("交易复核时段重复或长度不符")
            value = Trial(
                *map(finite, r[8:16]),
                *map(int, r[16:20]),
                r[20],
                finite(r[21]),
                int(r[22]),
                finite(r[23]),
                finite(r[24]),
            )
            if (
                not 0 <= value.dd <= 100
                or not 0 <= value.profitable <= 12
                or value.low > value.high
                or min(value.orders, value.partial, value.missed, value.expired) < 0
            ):
                raise ValueError("回撤、盈亏月份或成交数量无效")
            if (
                value.partial + value.expired > value.orders
                or min(value.residual, value.turnover, value.exposure) < 0
                or not value.top.isalnum()
                or not value.top.endswith("USDT")
                or (exclude and value.top == "LABUSDT")
            ):
                raise ValueError("成交状态或合约不符合回放条件")
            result[head][key] = value
    return result


def expected_paths():
    for year in HOURS:
        for kind, rules in BASES.items():
            count = 48 if kind == "schedule" else 6
            capitals = (0,) if kind == "schedule" else (0, 1)
            groups = (0, 1) if year == 2026 and kind != "schedule" else (0,)
            for omit, cap, arm in product(groups, capitals, range(len(rules))):
                yield (year, kind, omit, cap, arm), count


def merged(key, lag, values, control):
    year, family, excluded, cap, arm = key
    points = sorted(k for k in values if lag == -1 or k[1] == lag)
    cases = [values[k] for k in points]
    h = HOURS[year]
    deltas = [(values[k].net - control[k].net) / h for k in points]

    def mean(name):
        return fmean(getattr(r, name) for r in cases)

    top = sorted({r.top for r in cases}, key=lambda s: (-sum(r.top == s for r in cases), s))[0]
    return dict(
        year=year,
        kind=family,
        excluded=excluded,
        capital=cap,
        arm=arm,
        name=BASES[family][arm],
        lag=lag,
        count=len(points),
        hours=h,
        rate=mean("net") / h,
        low=min(r.net for r in cases) / h,
        high=max(r.net for r in cases) / h,
        change=fmean(deltas),
        better=sum(d > 1.0e-8 for d in deltas),
        worse=sum(d < -1.0e-8 for d in deltas),
        dd=mean("dd"),
        worst_dd=max(r.dd for r in cases),
        day=min(r.day for r in cases),
        debit=mean("debit") / h,
        funding=mean("funding") / h,
        gross=mean("exposure"),
        turnover=mean("turnover") / h,
        missed_value=mean("residual") / h,
        positive=mean("profitable"),
        partial=sum(r.partial for r in cases),
        orders=sum(r.orders for r in cases),
        missed=sum(r.missed for r in cases),
        expired=sum(r.expired for r in cases),
        leader=top,
        leading=sum(r.top == top for r in cases),
    )


def aggregate(groups):
    expected = dict(expected_paths())
    if set(groups) != set(expected):
        raise ValueError("回放缺少年度或规则对照")
    output = []
    for key, n in expected.items():
        rows = groups[key]
        if set(rows) != set(product(range(n), LAGS)):
            raise ValueError("起点或延迟未配对")
        control = groups[(*key[:4], 0)]
        for lag in (-1, *LAGS):
            output.append(merged(key, lag, rows, control))
    return output


def interactions(folder, rows):
    path = folder / "rechecked-components"
    stamp = json.loads((path / "conclusion.json").read_text())
    checked(folder / "component-stress.json", stamp["conditions"])
    checked(folder.parents[1] / "validate_periods.py", stamp["program"])
    checked(folder / "check-2023.json", stamp["holdout"])
    checked(folder / "refit-2023.json", stamp["upstream"])
    for f in ("report.csv", "effects.csv", "screen.csv", "months.csv"):
        checked(path / f, stamp["outputs"][f])
    groups = [(year, 0) for year in HOURS] + [(2026, 1)]
    for y, omit in groups:
        for tier in ("regular", "pressure"):
            name = f"{tier}-{y}-{omit}"
            origin = folder / "components" if y == 2026 else path
            checked(origin / name / "verified.json", stamp["evidence"][name])
    data = {}
    with (path / "report.csv").open(encoding="utf-8-sig", newline="") as f:
        for raw in csv.DictReader(f):
            y, omit, mode, arm = int(raw["年"]), int(raw["排除LAB"]), raw["条件"], int(raw["编号"])
            key = (y, omit, mode, arm)
            n, better, worse = map(int, (raw["组合数"], raw["改善"], raw["下降"]))
            if (
                key in data
                or n != (18 if mode == "常规" else 6)
                or min(better, worse) < 0
                or better + worse > n
                or not 0 <= arm < len(ARMS)
            ):
                raise ValueError("持仓信号分组错误")
            record = dict(
                year=y,
                excluded=omit,
                mode=mode,
                arm=arm,
                name=ARMS[arm],
                count=n,
                better=better,
                worse=worse,
                rate=finite(raw["每小时"]),
                change=finite(raw["增量"]),
                lo=finite(raw["增量下界"]),
                hi=finite(raw["增量上界"]),
                dd=finite(raw["平均回撤"]),
                drift=finite(raw["回撤变化"]),
                day=finite(raw["最差日"]),
                months=int(raw["改善月"]),
            )
            if record["lo"] > record["hi"] or not 0 <= record["months"] <= 12:
                raise ValueError("增量区间无效")
            data[key] = record
    reference = {
        (r["year"], r["excluded"], r["arm"]): r
        for r in rows
        if r["kind"] == "relative" and r["capital"] == 0 and r["lag"] == -1
    }
    expected = {(y, o, m, a) for y, o in groups for m, a in product(CONDITIONS, range(8))}
    if set(data) != expected:
        raise ValueError("缺少持仓信号交叉对照")
    for (year, omit, mode, arm), entry in data.items():
        base = data[year, omit, mode, 0]
        if (
            abs(entry["rate"] - base["rate"] - entry["change"]) > 1.0e-7
            or abs(entry["dd"] - base["dd"] - entry["drift"]) > 1.0e-7
        ):
            raise ValueError("持仓因素增量与对照不符")
        if mode == "常规" and arm in (0, 7):
            sample = reference[year, omit, 0 if arm == 0 else 2]
            if any(abs(entry[col] - sample[col]) > 1.0e-6 for col in ("rate", "dd", "change", "day")):
                raise ValueError("持仓信号两端与年度账本不符")
    return list(data.values())


def comparison(folder: Path):
    receipt, file = manifest(folder)
    groups = grouped(file)
    count = sum(map(len, groups.values()))
    if count != receipt["rows"]:
        raise ValueError("已核验的组合数量不符")
    tables = aggregate(groups)
    return dict(
        digest=receipt["sha256"],
        quality=receipt["quality"],
        trials=count,
        tables=tables,
        arms=interactions(folder, tables),
    )
