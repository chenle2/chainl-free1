from __future__ import annotations

import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path

from microstructure.watch import atomic_json
from .annual_report import annual_report
from .asset_sensitivity import exclude_contract
from .basket import timestamp, utc
from .comparable_replay import comparison
from .position_evidence import mixed, rankings
from .position_reports import position_report
from .valuation_intervals import totals


def read_rows(file, size):
    with file.open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.reader(fp)
        fields = next(reader)
        rows = list(reader)
    if not rows or len(fields) != size or any(len(row) != size for row in rows):
        raise ValueError(f"{file.name} 的列数或数据行数不符")
    return rows


def decimal(value):
    result = float(value)
    if not isfinite(result):
        raise ValueError("研究数据含非有限数值")
    return result


def check_rate(earned, hours, rate):
    if hours <= 0 or not isclose(earned / hours, rate, abs_tol=1.0e-6):
        raise ValueError("累计净收益、时长与平均值不一致")


def paper_rows(file, groups, stop, same_start):
    seen = set()
    results = []
    starts = {}
    for row in read_rows(file, 15):
        batch, label, key, since, until = row[:5]
        if (batch, key) in seen or stop != timestamp(until):
            raise ValueError("模拟账户重复或结算时刻不同")
        seen.add((batch, key))
        hours = int(row[5])
        first = timestamp(since)
        clock = "all" if same_start else batch
        if first != starts.setdefault(clock, first) or stop - first != hours * 3600:
            raise ValueError("共同时间未对齐")
        rate, net, dd = map(decimal, row[6:9])
        check_rate(net, hours, rate)
        if not 0 <= dd <= 100 or int(row[9]) < 0:
            raise ValueError("回撤或成交数超出范围")
        results.append(
            dict(
                batch=batch,
                label=label,
                model=key,
                start=since,
                end=until,
                hours=hours,
                rate=rate,
                net=net,
                dd=dd,
                trades=int(row[9]),
                fees=decimal(row[10]),
                funding=decimal(row[11]),
                reserve=decimal(row[12]),
                missing=int(row[13]),
                spread=decimal(row[14]) if row[14] else None,
            )
        )
    if seen != groups:
        raise ValueError("已结算账户与分组清单不匹配")
    return results


def factor_rows(folder, scope):
    prefixes = {}
    rows = []
    for row in read_rows(folder / "marginals.csv", 19):
        model, year, cap, factor = row[:4]
        number = int(row[12])
        positive = int(row[11])
        if not 0 <= positive <= number or number <= 0:
            raise ValueError("正增益起点数超出范围")
        low, high = map(decimal, row[17:19])
        if low > high:
            raise ValueError("重采样区间顺序错误")
        base, full = map(decimal, row[15:17])
        key = model, year, cap
        item = prefixes.setdefault(key, dict(base=base, full=full, by={}))
        if base != item["base"] or full != item["full"] or factor in item["by"]:
            raise ValueError("交易因素口径不一致")
        item["by"][factor] = decimal(row[8])
        rows.append(
            dict(
                scope=scope,
                model=model,
                year=year,
                cap=cap,
                factor=factor,
                days=int(row[4]),
                delta=decimal(row[5]),
                median=decimal(row[6]),
                removed=decimal(row[7]),
                contribution=decimal(row[8]),
                positive=positive,
                count=number,
                cost=decimal(row[13]),
                funding=decimal(row[14]),
                base=base,
                full=full,
                low=low,
                high=high,
            )
        )
    for item in prefixes.values():
        if len(item["by"]) != 4 or not isclose(
            sum(item["by"].values()), item["full"] - item["base"], abs_tol=1.0e-7
        ):
            raise ValueError("分项贡献与整体增益不符")
    return rows


def entry_comparison(folder):
    if not (folder / "status.json").is_file():
        return None
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    models = {item["group"]: item for item in status["rows"]}
    hours = status["hours"]
    if status["through"] - status["first"] != hours * 3600:
        raise ValueError("入选复核账本的结算时长有误")
    expected = {}
    result = []
    for row in read_rows(folder / "compare.csv", 16):
        key, name, mode, start, stop = row[:5]
        if (
            timestamp(start) != status["first"]
            or timestamp(stop) != status["through"]
            or int(row[5]) != hours
        ):
            raise ValueError("入选复核组缺少统一结算时刻")
        entry = models[key]
        net = decimal(row[6])
        if key in expected or not isclose(entry["net"], net, abs_tol=1.0e-8):
            raise ValueError("入选复核组的累计收益与账本不符")
        expected[key] = name
        rate = delta = None
        if hours:
            rate = decimal(row[7])
            check_rate(net, hours, rate)
            delta = rate - models[key.removeprefix("confirm-")]["rate"]
            if not isclose(delta, decimal(row[8]), abs_tol=1.0e-8):
                raise ValueError("入选复核与原规则的净收益差不符")
        result.append(
            dict(
                model=key,
                family=name,
                rule=mode,
                net=net,
                rate=rate,
                delta=delta,
                dd=decimal(row[9]),
                trades=int(row[10]),
                fees=decimal(row[12]),
                funding=decimal(row[13]),
            )
        )
    if set(expected) != set(models):
        raise ValueError("入选复核清单与账本不匹配")
    return dict(
        start=utc(status["first"]),
        end=utc(status["through"]),
        hours=hours,
        finished=status["finished"],
        rows=result,
    )


def historical_entries(file):
    samples = {}
    for row in read_rows(file, 21):
        stamp, _, rule, budget, start, stop = row[:6]
        if int(row[14]) or timestamp(stop) - timestamp(start) != int(row[6]) * 3600:
            raise ValueError("成交价格未完整覆盖或回放时长错误")
        tag = stamp.rsplit("-", 1)[-1]
        group = samples.setdefault((tag, budget), dict(period=tag, cap=budget, start=start, end=stop))
        group[rule] = dict(
            rate=decimal(row[7]), dd=decimal(row[8]), fills=int(row[13]), cost=decimal(row[11])
        )
    if not all("core" in row and "confirm" in row for row in samples.values()):
        raise ValueError("历史回放缺少原规则或复核规则")
    return list(samples.values())


def additional_batches(live, stop, base, expanded):
    path = live / ("all-82.csv" if expanded else "all-78.csv")
    if not path.is_file():
        return []
    identity = set(base)
    sources = {}
    batches = [("confirmation", "入选复核"), ("disparity", "持仓差异")]
    if expanded:
        batches.append(("participation", "账户比例对照"))
    for directory, batch in batches:
        folder = live / directory
        trial = json.loads((folder / "trial.json").read_text(encoding="utf-8"))
        for model in trial["versions"]:
            if Path(model).name != model or model in (".", ".."):
                raise ValueError("模型标识无效")
            record = json.loads((folder / model / "paper.json").read_text(encoding="utf-8"))
            if record["model"] != trial["versions"][model] or record["first"] != trial["start"]:
                raise ValueError("增补批次的模型或开始时间不一致")
            identity.add((batch, model))
            sources[(batch, model)] = record
    joint = paper_rows(path, identity, stop, True)
    for item in joint:
        key = item["batch"], item["model"]
        if key not in sources:
            continue
        record = sources[key]
        begin = timestamp(item["start"])
        rows = [row for row in record["hours"] if begin <= row["start"] < stop]
        if [row["start"] for row in rows] != list(range(begin, stop, 3600)) or any(
            row["invalid"] or row["end"] != row["start"] + 3600 for row in rows
        ):
            raise ValueError("增补批次的逐小时结算不连续")
        net = sum(sum(row["pnl"].values()) for row in rows)
        if not isclose(net, item["net"], abs_tol=1.0e-6):
            raise ValueError("增补批次的净收益与原账本不同")
    return joint


def compile_report(live, factors):
    status = json.loads((live / "intervals.json").read_text(encoding="utf-8"))
    stop = status["stop"]
    batches = status["batches"]
    groups = {(b["label"], r["name"]) for b in batches for r in b["rows"] if b["start"] < stop}
    if not groups or len(groups) != sum(len(b["rows"]) for b in batches if b["start"] < stop):
        raise ValueError("账户清单为空或重复")
    ready = all(b["start"] < stop for b in batches)
    same = "all-clock.csv" if ready and (live / "all-clock.csv").is_file() else "same-clock.csv"
    own = "all-by-start.csv" if (live / "all-by-start.csv").is_file() else "by-start.csv"
    common = paper_rows(live / same, groups, stop, True)
    starts = paper_rows(live / own, groups, stop, False)
    joint = additional_batches(live, stop, groups, False)
    extended = additional_batches(live, stop, groups, True)
    ranked = {(b["label"], r["name"]): (b["start"], r) for b in batches for r in b["rows"]}
    for row in common + starts + joint + extended:
        if (row["batch"], row["model"]) not in ranked:
            continue
        origin, r = ranked[row["batch"], row["model"]]
        if len(r["pnl"]) * 3600 != stop - origin or origin > timestamp(row["start"]):
            raise ValueError("缺少已结算小时")
        length = row["hours"]
        offset = len(r["pnl"]) - length
        segments = r.get("combined", [])
        net, _, _ = totals(r["pnl"], segments, offset, length, 10000.0)
        if not isclose(net, row["net"], abs_tol=1.0e-6):
            raise ValueError("模拟账本逐时损益不一致")
        row["combined"] = [v["start"] for v in segments if offset <= v["index"]]
    extra = []
    for scope, path in factors:
        extra.extend(factor_rows(path, scope))
    return dict(
        end=utc(stop),
        capital=10000,
        common=common,
        joint=joint,
        extended=extended,
        by_batch=starts,
        factors=extra,
        entry=entry_comparison(live / "confirmation"),
        pending=sum(len(b["rows"]) for b in batches if b["start"] >= stop),
        unavailable=status.get("unavailable", 0),
        missing_boundary=status.get("missing_boundary"),
        skipped=status.get("skipped", []),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", type=Path, required=True)
    parser.add_argument("--factor", nargs=2, action="append", default=[])
    parser.add_argument("--entry-history", type=Path)
    parser.add_argument("--positions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compile_report(args.live, [(label, Path(folder)) for label, folder in args.factor])
    if args.entry_history:
        report["entry_history"] = historical_entries(args.entry_history)
    if args.positions:
        report["positions"] = position_report(args.live, args.positions)
        folder = args.positions / "iteration/minute-fills"
        if (folder / "calibrated-four/trials.json").is_file():
            report["replay"] = comparison(folder)
            report["replay"]["pace"] = rankings(folder)
            report["replay"]["limits"] = mixed(folder, report["replay"]["arms"])
        verified = args.positions / "execution-reviewed.json"
        if verified.is_file():
            execution = json.loads(verified.read_text(encoding="utf-8"))
            if execution["missing"] or (execution["cases"], len(execution["rows"])) not in {
                (324, 18),
                (450, 25),
            }:
                raise ValueError("成交复核不完整")
            report["execution"] = execution
            execution["pricing_review"] = "原始档位均价存在倒挂，收益与回撤仅供历史对照"
        if (args.positions / "annual-verified.json").is_file():
            report["annual"] = annual_report(args.positions)
            report["annual"]["pricing_review"] = "原始档位均价存在倒挂，收益与回撤仅供历史对照"
            if (args.positions / "annual-assets.json").is_file():
                annual = report["annual"]
                annual["exclusion"] = exclude_contract(args.positions, annual)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, report)
    print(report["end"], len(report["common"]), report["pending"], len(report["factors"]))


if __name__ == "__main__":
    main()
