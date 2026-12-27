from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .group_ledger import read
from .live_table import write
from .regime_observation import digest


def prior_estimates(base):
    source = base / "classification/refit-bridge.csv"
    groups = defaultdict(list)
    with source.open(encoding="utf-8-sig") as stream:
        for row in list(csv.reader(stream))[1:]:
            if row[2] != "正常" or row[0] < "2026-05":
                continue
            groups[row[1], row[3]].append((int(row[4]), float(row[5])))
    data = {}
    for identity, samples in groups.items():
        hours = sum(x[0] for x in samples)
        if len(samples) != 8 or hours != 5712:
            raise ValueError("固定模型与先前数据重训的核对区间不同")
        data[identity] = math.fsum(x[1] for x in samples) / hours
    return data


def uninterrupted(base, kind):
    input_file = base / "classification" / f"price-{kind}.csv"
    result = defaultdict(list)
    with input_file.open(encoding="utf-8-sig") as data:
        for row in csv.DictReader(data):
            if int(row["小时数"]) != 5712:
                raise ValueError("连续持仓验证时长不符")
            net = float(row["每小时净收益"])
            control = float(row["对照每小时"])
            if (
                abs(net * 5712 - float(row["累计净收益"])) > 1.0e-5
                or abs(net - control - float(row["增量"])) > 1.0e-7
            ):
                raise ValueError("连续持仓净收益不符")
            result[row["账户"]].append(
                dict(
                    test=row["条件"],
                    version=row["版本"],
                    net=net,
                    baseline=control,
                    difference=net - control,
                    drawdown=float(row["回撤%"]),
                    improved=int(row["改善月份"]),
                    saved=float(row["费用节省"]),
                    low=float(row["配对下界"]),
                    high=float(row["配对上界"]),
                    opening=float(row["核对期初净值"]),
                    failed=row["耗尽 UTC"] or None,
                )
            )
    if len(result) != 8:
        raise ValueError("跨月验证缺少币价组账户")
    return result


def comparisons(accounts):
    for account in accounts:
        for case in account["comparisons"]:
            yield [
                account["uid"],
                utc(account["first"]),
                utc(account["end"]),
                case["name"],
                case["months"],
                case["hours"],
                case["base"],
                case["result"],
                case["increment"],
                case["lower"],
                case["upper"],
                case["stress"],
                case["later"],
                case["base_mdd"] * 100,
                case["mdd"] * 100,
                case["win_months"],
                case["loss_reduction"],
                case["forgone"],
                case["idle_contribution"],
                case["concentration"],
                case["active"],
                account["revisions"],
                account["reversals"],
                "通过" if case["qualified"] else "继续研究",
                "、".join(case["failed"]),
            ]


def refresh(base, original, output):
    source = base / "rolling-recheck/summary"
    initial = read(original / "index.json")
    updated = read(source / "index.json")
    fixed = read(base / "fixed-recheck/summary/index.json")
    inputs = prior_estimates(base)
    carry = uninterrupted(base, "continuity")
    fresh_balances = uninterrupted(base, "independent")
    recalculated = {v["uid"]: v for v in updated["accounts"]}
    fixed_results = {v["uid"]: v for v in fixed["accounts"]}
    if len(recalculated) != 8 or set(recalculated) != set(fixed_results):
        raise ValueError("逐时账户不完整")
    for comparison in [updated, fixed]:
        if (
            comparison["end"] != initial["end"]
            or comparison["signature"] != initial["signature"]
            or comparison["parameters"] != initial["parameters"]
        ):
            raise ValueError("验证方法或时间终点不同")
    bridges = []
    output.mkdir(exist_ok=True, parents=True)
    checked = []
    paths = {}
    for old in initial["accounts"]:
        uid = old["uid"]
        correction = None
        if uid in recalculated:
            item = read(source / f"{uid}.json")
            fresh = item["summary"]
            if (
                fresh != recalculated[uid]
                or fresh["version"] != old["version"]
                or fresh["first"] != timestamp("2026-05-01")
            ):
                raise ValueError("重新训练的策略家族、起点或验证结果有误")
            if any(t["fit_end"] + 86400 > t["start"] for t in item["months"]):
                raise ValueError("滚动再训练的标签时间过晚")
            names = ("固定旧回放", "固定新回放", "月初更新")
            values = [inputs[uid, k] for k in names]
            for i, group in enumerate((old, fixed_results[uid], fresh)):
                if any(abs(row["base"] - values[i]) > 1.0e-7 for row in group["comparisons"]):
                    raise ValueError("模型重训、执行修正及前期收益归因未对齐")
            correction = dict(
                initial=values[0],
                execution=values[1],
                retrained=values[2],
                fits=uid != "original.hour-v1",
                prior_digest=digest(original / (uid + ".json")),
                updated_digest=digest(source / (uid + ".json")),
            )
            bridges.append([uid, 5712, *values, values[1] - values[0], values[2] - values[1]])
            correction.update(continuity=carry[uid], independent=fresh_balances[uid])
        else:
            item = read(original / f"{uid}.json")
            fresh = old
            if old != item["summary"]:
                raise ValueError("策略历史验证结果与索引不符")
        save = output / (uid + ".json")
        atomic_json(save, dict(**item, correction=correction))
        paths[uid] = digest(save)
        checked.append(fresh)
    with (original / "paired.csv").open(encoding="utf-8-sig") as stream:
        columns = next(csv.reader(stream))
    matrix = list(comparisons(checked))
    if any(len(row) != len(columns) for row in matrix):
        raise ValueError("导出字段与比较表不符")
    write(output / "paired.csv", columns, matrix)
    write(
        output / "legacy-method.csv",
        ["账户", "小时", "原记录", "按同方向仓位规则修正", "按月初可用数据重训", "执行修正差额", "重训差额"],
        bridges,
    )
    atomic_json(
        output / "index.json",
        dict(**dict(initial, accounts=checked), hashes=paths, original=digest(original / "index.json")),
    )
    print(len(checked), len(bridges), digest(output / "index.json"))


def main():
    cli = argparse.ArgumentParser()
    for tag in ("base", "original", "output"):
        cli.add_argument("--" + tag, type=Path, required=True)
    a = cli.parse_args()
    refresh(a.base, a.original, a.output)


if __name__ == "__main__":
    main()
