from __future__ import annotations

import csv
from collections import defaultdict
from math import isclose, isfinite

from .basket import timestamp
from .group_ledger import read
from .regime_observation import digest

LIMIT = 900
HOURS = 8592
VARIANTS = {(phase, lag) for phase in range(6) for lag in (0, 60, 180)}
LAYOUT = {
    "annual-binding.csv": 20,
    "annual-coverage.csv": 12,
    "annual-pair.csv": 12,
    "annual-effect.csv": 16,
    "annual-wait.csv": 17,
}


def values(row):
    data = list(map(float, row))
    if not all(map(isfinite, data)):
        raise ValueError("复核表含非有限数值")
    return data


def same(a, b):
    if not isclose(a, b, abs_tol=1e-7, rel_tol=1e-10):
        raise ValueError("年度收益分解与原始结果不一致")


def files(folder):
    proof = read(folder / "annual-verified.json")
    if set(proof["sources"]) != LAYOUT.keys():
        raise ValueError("年度复核缺少来源")
    records = {}
    for name, width in LAYOUT.items():
        path = folder / name
        if digest(path) != proof["sources"][name]:
            raise ValueError("年度成交复核文件已变化")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            title = next(reader)
            rows = list(reader)
        if len(title) != width or any(len(row) != width for row in rows):
            raise ValueError(f"{name}字段不完整")
        records[name] = rows
    return records, proof


def audit_orders(records):
    data = defaultdict(dict)
    for r in records:
        key = tuple(r[:3])
        phase, lag, seconds, total, book, tape, slow, absent, expired = map(int, r[3:])
        case = phase, lag
        if case not in VARIANTS or case in data[key] or not 0 < seconds <= LIMIT:
            raise ValueError("年度成交复核的时间或用例重复")
        if (
            absent != 0
            or total <= 0
            or min(book, tape, slow, expired) < 0
            or book + tape + slow + expired != total
        ):
            raise ValueError("报价缺失或成交笔数不一致")
        data[key][case] = dict(total=total, expired=expired, book=book, tape=tape, slow=slow)
    if len(data) != 12 or any(set(cases) != VARIANTS for cases in data.values()):
        raise ValueError("年度成交对照缺失")
    return data


def aggregate(records, cases):
    groups = {}
    for r in records:
        family, kind, cap, mode = r[:4]
        key = family, kind, cap
        if key not in cases or key in groups or mode not in {"年初", "逐月"}:
            raise ValueError("策略对照不一致")
        hours, n, est, net, original, low, high, minute, three, pos, risk, held, unit, cost, carry, raw = (
            values(r[4:])
        )
        if not (
            hours == HOURS
            and n == 6
            and low <= net + 1e-7
            and net <= high + 1e-7
            and low <= original <= high
            and pos.is_integer()
            and 0 <= pos <= 6
            and 0 <= risk <= 100
            and held > 0
        ):
            raise ValueError("年度汇总的收益范围或风险有误")
        same(raw, net + cost + carry)
        same(unit, net * 10000 / held)
        groups[key] = dict(
            family=family,
            rule=kind,
            cap=cap,
            reset=mode,
            estimate=est,
            rate=net,
            minute=minute,
            three=three,
            worst=low,
            best=high,
            positive=int(pos),
            fees=cost,
            funding=carry,
            drawdown=risk,
            exposure=held,
            unit=unit,
            original=original,
            fills=sum(x["total"] for x in cases[key].values()),
            missing=0,
            matched={},
        )
    if groups.keys() != cases.keys():
        raise ValueError("年度汇总缺少策略")
    return groups


def pair_results(pairs, groups):
    for r in pairs:
        key = tuple(r[:3])
        lag = int(r[3])
        effect, middle, low, high, up, cost, carry, price = values(r[4:])
        if key not in groups or lag not in (0, 60, 180):
            raise ValueError("配对条件有误")
        item = groups[key]
        control = groups[item["family"], "原规则", item["cap"]]
        if item["reset"] != control["reset"] or str(lag) in item["matched"]:
            raise ValueError("配对本金或调仓时点有误")
        column = {0: "rate", 60: "minute", 180: "three"}[lag]
        same(effect, item[column] - control[column])
        same(price, effect + cost + carry)
        if lag == 0:
            same(cost, item["fees"] - control["fees"])
            same(carry, item["funding"] - control["funding"])
        if not (
            low <= middle <= high and low - 1e-7 <= effect <= high + 1e-7 and up.is_integer() and 0 <= up <= 6
        ):
            raise ValueError("配对结果分布有误")
        item["matched"][str(lag)] = dict(net=effect, better=int(up), fee=cost, carry=carry, price=price)
    if any(len(x["matched"]) != 3 for x in groups.values()):
        raise ValueError("年度配对延迟不完整")


def intervals(records, groups):
    keys = {
        (x["family"], x["cap"]): x for x in groups.values() if x["reset"] == "年初" and x["rule"] != "原规则"
    }
    used = set()
    for r in records:
        pair = tuple(r[:2])
        lag = r[2]
        if pair not in keys or (pair, lag) in used:
            raise ValueError("年度区间重复或缺少对应策略")
        entry = keys[pair]["matched"][lag]
        gain, week_low, week_high, low, high, trim, best3, best7, positive, negative = values(r[3:13])
        same(entry["net"], gain)
        if not (week_low <= week_high and low <= high and 0 <= positive + negative <= 358):
            raise ValueError("区间或交易日期有误")
        entry.update(weeks=[week_low, week_high], months=[low, high], trim=[trim, best3, best7])
        used.add((pair, lag))
    if len(used) != 12 or len(keys) != 4:
        raise ValueError("逐日增益核验不完整")


def delayed(records):
    seen = set()
    waits = []
    for row in records:
        when = timestamp(row[3])
        filled = timestamp(row[7])
        size, lag = values(row[5:7])
        delay, band, depth, price, part = values(row[8:13])
        missing, before, after = values(row[14:])
        key = tuple(row[:5]) + (lag,)
        if key in seen or not (
            31 <= delay < LIMIT
            and lag in (0, 60, 180)
            and filled - when == lag + delay
            and part < abs(size) <= depth
            and 0 < band <= 1
            and price > 0
            and missing >= 1
            and len(row[13]) == 64
        ):
            raise ValueError("延迟盘口与委托不一致")
        seen.add(key)
        waits.append(
            dict(
                symbol=row[4], time=row[3], size=size, lag=lag, wait=delay, price=price, delta=after - before
            )
        )
    return waits


def annual_report(folder):
    data, proof = files(folder)
    cases = audit_orders(data["annual-coverage.csv"])
    groups = aggregate(data["annual-binding.csv"], cases)
    pair_results(data["annual-pair.csv"], groups)
    intervals(data["annual-effect.csv"], groups)
    waits = delayed(data["annual-wait.csv"])
    sources = {
        k: sum(x[k] for v in cases.values() for x in v.values())
        for k in ("total", "book", "tape", "slow", "expired")
    }
    return dict(
        first="2026-01-01",
        until="2026-12-25",
        starts=6,
        hours=HOURS,
        max_seconds=LIMIT,
        cases=12 * len(VARIANTS),
        fills=sources["total"],
        missing=0,
        rows=list(groups.values()),
        counts=sources,
        supplement=waits,
        sources=proof["sources"],
    )
