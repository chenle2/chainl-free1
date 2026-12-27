from __future__ import annotations

import csv
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path

from .basket import timestamp, utc


def receipt(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def load(file):
    return json.loads(file.read_text(encoding="utf-8"))


def rows(path, size):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        values = list(reader)
    if not values or len(header) != size or any(len(row) != size for row in values):
        raise ValueError("持仓因素报告字段不符")
    return values


def measure(file):
    output = []
    for r in rows(file, 17):
        if r[0] != "大户持仓比相对全体账户比" or int(r[1]) != 1:
            continue
        output.append(
            dict(
                period=r[3],
                interval=int(r[2]),
                months=int(r[4]),
                hours=int(r[5]),
                rate=float(r[6]),
                stress=float(r[7]),
                lag=float(r[8]),
                median=float(r[9]),
                positive=int(r[12]),
                worst=float(r[16]),
            )
        )
    if not output or len(set((row["period"], row["interval"]) for row in output)) != len(output):
        raise ValueError("持仓因素历史回放缺失或重复")
    return sorted(output, key=lambda v: v["interval"])


def read_signal(folder):
    proof = load(folder / "issued.json")
    when = proof["time"]
    table = folder / "factors.csv"
    if receipt(table) != proof["sha256"][table.name] or proof["issued_ms"] >= when * 1000:
        raise ValueError("实时交易因素有变或记录时间异常")
    data = []
    for row in rows(table, 12):
        if timestamp(row[0]) != when or timestamp(row[1]) != when - 3600:
            raise ValueError("参与计算的行情时刻不一致")
        close, index, flow, change, spread, relative, large, all_accounts, move = map(float, row[3:])
        if not all(
            isfinite(v) for v in (close, index, flow, change, spread, relative, large, all_accounts, move)
        ):
            raise ValueError("交易因素值异常")
        if min(close, index, large, all_accounts) <= 0 or abs(flow) > 100 or change < -100:
            raise ValueError("交易因素值越界")
        if not isclose(1 + spread / 10000, close / index, abs_tol=1e-8) or not isclose(
            1 + relative / 100, large / all_accounts, abs_tol=1e-8
        ):
            raise ValueError("合约溢价或多空比与原始读数不符")
        data.append(
            dict(
                symbol=row[2],
                flow=flow,
                interest=change,
                premium=spread,
                relative=relative,
                large=large,
                accounts=all_accounts,
                move=move,
            )
        )
    if len(data) != 20 or len({r["symbol"] for r in data}) != 20:
        raise ValueError("实时交易因素合约数量或唯一性异常")
    ascending = sorted(data, key=lambda v: v["relative"])
    for i, row in enumerate(ascending):
        row["selected"] = "空头" if i < 4 else "多头" if i >= len(data) - 4 else ""
    return dict(
        target=utc(when),
        cutoff=utc(when - 3600),
        recorded=utc(proof["issued_ms"] // 1000),
        quotes=ascending[::-1],
    )


def paired_results(folder):
    if not (folder / "status.json").exists():
        return None
    status = load(folder / "status.json")
    models = {x["group"]: x for x in status["rows"]}
    hours = status["hours"]
    if status["through"] - status["first"] != hours * 3600 or len(models) != 3:
        raise ValueError("持仓对照时长或账户数异常")
    results = []
    for row in rows(folder / "compare.csv", 12):
        key = row[0]
        if (
            timestamp(row[2]) != status["first"]
            or timestamp(row[3]) != status["through"]
            or int(row[4]) != hours
        ):
            raise ValueError("持仓对照时间错位")
        total = float(row[5])
        if not isclose(total, models[key]["net"], abs_tol=1e-8):
            raise ValueError("持仓对照净收益不一致")
        if hours and not isclose(total / hours, float(row[6]), abs_tol=1.0e-8):
            raise ValueError("持仓对照时均收益不一致")
        results.append(
            dict(
                interval=int(row[1]),
                rate=total / hours if hours else None,
                net=total,
                dd=float(row[7]),
                fills=int(row[8]),
                fees=float(row[9]),
                funding=float(row[10]),
                spread=float(row[11]),
            )
        )
    if sorted(r["interval"] for r in results) != [6, 12, 24]:
        raise ValueError("持仓对照须包含三种调仓周期")
    return dict(
        start=utc(status["first"]),
        end=utc(status["through"]),
        hours=hours,
        rows=results,
        finished=status["finished"],
    )


def control_results(folder):
    if not (folder / "status.json").is_file():
        return None
    status = load(folder / "status.json")
    models = {item["group"]: item for item in status["rows"]}
    if len(models) != 4 or status["through"] - status["first"] != status["hours"] * 3600:
        raise ValueError("持仓因素对照账户数量或期间不符")
    trial = load(folder / "trial.json")
    if set(trial["versions"]) != set(models):
        raise ValueError("持仓因素账户清单有变")
    samples = []
    for row in rows(folder / "compare.csv", 15):
        key = row[0]
        if (
            timestamp(row[3]) != status["first"]
            or timestamp(row[4]) != status["through"]
            or int(row[5]) != status["hours"]
        ):
            raise ValueError("持仓因素对照的起止时间不同")
        if not isclose(float(row[6]), models[key]["net"], abs_tol=1.0e-7):
            raise ValueError("持仓因素对照的净收益不同")
        rate = None
        change = None
        if status["hours"]:
            rate = models[key]["rate"]
            change = rate - models[key.removesuffix("-buffer")]["rate"]
            if not isclose(rate, float(row[7]), abs_tol=1.0e-7) or not isclose(
                change, float(row[8]), abs_tol=1.0e-7
            ):
                raise ValueError("持仓因素对照的净增益不同")
        samples.append(
            dict(
                model=key,
                family=row[1],
                preference=float(row[2]),
                net=float(row[6]),
                rate=rate,
                delta=change,
                dd=float(row[9]),
                fills=int(row[10]),
                fees=float(row[11]),
                spread=float(row[12]),
                funding=float(row[13]),
                reserve=float(row[14]),
            )
        )
    if {r["model"] for r in samples} != set(models) or len(samples) != len(models):
        raise ValueError("持仓因素对照账户有重复或缺失")
    return dict(
        start=utc(status["first"]),
        end=utc(status["through"]),
        hours=status["hours"],
        rows=samples,
        finished=status["finished"],
    )


def position_report(live: Path, source: Path):
    current = paired_results(live / "disparity")
    stop = timestamp(current["end"]) if current else None
    items = sorted(
        file.parent
        for file in (source / "observations").glob("*/issued.json")
        if file.parent.name.isdecimal() and (stop is None or int(file.parent.name) <= stop)
    )
    snapshot = read_signal(items[-1]) if items else None
    return dict(
        live=current,
        history=measure(source / "direct-summary.csv"),
        signal=snapshot,
        controls=control_results(live / "participation"),
    )
