from __future__ import annotations

import csv
from collections import defaultdict
from math import fsum

from .annual_report import same, values
from .basket import timestamp
from .group_ledger import read
from .regime_observation import digest


MOMENTUM = "adaptive-6h-direction-first-selloff-momentum"
NAMES = {
    prefix + name: (group, "入选复核" if prefix else "原规则")
    for prefix in ("", "confirm-")
    for name, group in ((MOMENTUM, "分批动量"), ("relative-" + MOMENTUM, "动量与相对收益调仓"))
}
LAGS = {0: "rate", 60: "minute", 180: "three"}
FILES = {"changes.json", "checks.json", "yearless3.csv", "yearless3-regimes.csv", "yearless3-proof.json"}


def market_inputs(folder, manifest):
    if set(manifest) != FILES or any(digest(folder / name) != manifest[name] for name in FILES):
        raise ValueError("排除合约的输入摘要不完整")
    pool = read(folder / "changes.json")
    months = read(folder / "checks.json")
    if len(months) != 12 or pool["asset"] != "LABUSDT":
        raise ValueError("替补合约或评估月份不一致")
    switches = pool["months"]
    inspected = set()
    for i, item in enumerate(months, 1):
        key = f"2026-{i:02}"
        t = timestamp(key + "-01")
        names = item["symbols"]
        if (
            item["month"] != key
            or timestamp(item["training"]) > t - 86400
            or len(names) != 20
            or len(set(names)) != 20
            or pool["asset"] in names
        ):
            raise ValueError("排除合约后的名单或训练截止时点不正确")
        for date, decision in switches.items():
            if timestamp(date) != t:
                continue
            if (
                timestamp(decision["input_end"]) >= t
                or decision["entrant"] != names[-1]
                or not 1 <= decision["old_rank"] <= 20
            ):
                raise ValueError("替补名单与当期决策不符")
            inspected.add(date)
    if inspected != set(switches) or not switches:
        raise ValueError("无法核对名单生效月份")
    return [dict(month=k[:7], name=v["entrant"]) for k, v in sorted(switches.items())]


def table(path, width):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        if len(next(rows)) != width:
            raise ValueError("单币影响数据列数有误")
        for row in rows:
            if len(row) != width:
                raise ValueError("单币影响记录长度有误")
            yield row


def intervals(folder):
    periods = defaultdict(list)
    for record in table(folder / "yearless3-regimes.csv", 14):
        name, cap, delay, stage, start, stop = record[:6]
        hours, reference, updated, result, price, saved, carry, exposure = values(record[6:])
        same(timestamp(start) + hours * 3600, timestamp(stop))
        same(reference + result, updated)
        same(price + saved + carry, result)
        periods[name, cap, int(delay)].append(
            dict(
                start=start,
                stop=stop,
                base=reference,
                alternate=updated,
                price=price,
                fees=saved,
                funding=carry,
                stage=stage,
                exposure=exposure,
            )
        )
    for rows in periods.values():
        rows.sort(key=lambda r: r["start"])
        if (
            rows[0]["start"] != "2026-01-01"
            or rows[-1]["stop"] != "2026-12-25"
            or len(rows) != 4
            or any(x["stop"] != y["start"] for x, y in zip(rows, rows[1:]))
        ):
            raise ValueError("分期损益时点不连续")
        same(rows[0]["base"], rows[0]["alternate"])
    return periods


def exclude_contract(root, annual):
    manifest = read(root / "annual-assets.json")
    folder = root / "iteration/without-lab"
    switches = market_inputs(folder, manifest)
    receipt = read(folder / "yearless3-proof.json")
    if receipt["missing"] or any(
        digest(root / name) != receipt["source"][name] for name in ("yearless3.csv", "yentry-year6.csv")
    ):
        raise ValueError("重算成交记录尚未核对")
    original = {(v["family"], v["rule"], v["cap"]): v for v in annual["rows"] if v["reset"] == "年初"}
    by_time = intervals(folder)
    verified = set()
    total = 0
    for r in table(folder / "yearless3.csv", 21):
        name, cap = r[:2]
        lag = int(r[2])
        key = name, cap, lag
        if name not in NAMES or lag not in LAGS or key in verified or key not in by_time:
            raise ValueError("单币压力测试情景无效")
        verified.add(key)
        item = original[(*NAMES[name], cap)]
        (
            before,
            removed,
            estimated,
            new_estimate,
            after,
            diff,
            impact,
            low,
            high,
            positive,
            risk,
            fills,
            absent,
            unquoted,
            trimmed,
            days,
        ) = values(r[3:19])
        if not (
            absent == unquoted == 0
            and fills > 0
            and fills.is_integer()
            and low - 1e-6 <= after <= high + 1e-6
            and positive.is_integer()
            and 0 <= positive <= 6
            and 0 <= risk <= 100
            and 0 <= days <= 358
        ):
            raise ValueError("未完成成本核对或收益范围异常")
        same(before, item[LAGS[lag]])
        same(estimated, item["estimate"])
        same(after - before, diff)
        same(after - removed, impact)
        same(fsum(v["base"] for v in by_time[key]) / annual["hours"], before)
        same(fsum(v["alternate"] for v in by_time[key]) / annual["hours"], after)
        item.setdefault("sensitivity", {})[str(lag)] = dict(
            removed=removed,
            net=after,
            difference=diff,
            reallocated=impact,
            drawdown=risk,
            profitable=int(positive),
            rates=[low, high],
            estimate=new_estimate,
            trimmed=trimmed,
            positive_days=int(days),
            terms=by_time[key],
        )
        total += int(fills)
    if not (
        len(original) == 8
        and len(verified) == len(by_time) == 24
        and all(len(item["sensitivity"]) == 3 for item in original.values())
    ):
        raise ValueError("排除合约的年度对照缺失")
    return dict(changes=switches, fills=total, cases=144, sources=manifest)
