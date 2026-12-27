from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
import math
from pathlib import Path

from microstructure.watch import atomic_json
from .basket import utc
from .group_ledger import read
from .loss_attribution import CAUSES, cycle
from .live_table import write
from .reconcile import recompute


COHORTS = {
    "original": "原账户",
    "aligned": "同步模拟",
    "adaptive": "占比对照",
    "staggered": "分批对照",
    "relative": "相对收益对照",
    "confirmation": "入选复核",
    "disparity": "持仓差异",
    "participation": "账户比例对照",
}


def series(live, original, aligned):
    folders = {k: live / k for k in COHORTS}
    folders.update(original=original, aligned=aligned)
    for batch, folder in folders.items():
        if not folder.is_dir():
            continue
        for state in sorted(folder.glob("*/paper.json")):
            yield batch, state.parent


def labels(live):
    names = {}
    for code in ("all-82", "all-78", "all-by-start"):
        table = live / (code + ".csv")
        if not table.exists():
            continue
        with table.open(encoding="utf-8-sig") as stream:
            for r in list(csv.reader(stream))[1:]:
                names[r[0], r[2]] = r[1]
    return names


def verdict(row):
    if row["combined"]:
        return "中间时点缺少盘口，两小时合计"
    if row["skipped"]:
        return "缺少原始估值盘口，本轮没有调仓"
    if row["cost_flip"]:
        return "价格损益非负，扣费及平仓估值后亏损"
    if row["driver"] == "direction" and row["direction_grade"] == "相反":
        return "方向损失为主，六小时预测符号相反"
    if row["driver"] == "direction" and row["direction_grade"] == "一致":
        return "短时逆向，六小时预测符号一致"
    if row["driver"] == "direction" and row["direction_grade"] == "等待到期":
        return "短时逆向，预测窗口尚未结束"
    if row["driver"] == "direction" and row["scene"] in ("固定空头", "固定多头"):
        return "固定方向与本期市场走势相反"
    return row["driver_text"] + "的负贡献最大" if row["driver_text"] else "本期无净亏损"


def update(registry, identity, version, row, step):
    key = "|".join([identity, str(row["start"]), str(row["end"])])
    latest = dict(
        through=step,
        model=version,
        net=round(row["net"], 8),
        driver=row["driver"],
        evidence=verdict(row),
        direction=row["direction_grade"],
    )
    prior = registry.get(key, [])
    if prior and any(prior[-1][k] != latest[k] for k in ("model", "driver", "net")):
        raise ValueError(f"{key} 既有成交事实发生变化")
    if not prior or any(prior[-1][k] != latest[k] for k in ("evidence", "direction")):
        if prior and step <= prior[-1]["through"]:
            raise ValueError("不能倒写归因修订")
        prior.append(latest)
    registry[key] = prior
    return len(prior)


def build(live, original, aligned, quotes, output):
    prices = read(quotes)
    step = prices["stop"]
    output.mkdir(parents=True, exist_ok=True)
    names = labels(live)
    log = output / "verdict-history.json"
    registry = read(log) if log.exists() else {}
    rows = []
    summaries = []
    components = []
    directions = {}
    individual = {}
    for batch, folder in series(live, original, aligned):
        uid = batch + "." + folder.name
        if uid in individual:
            raise ValueError("账户标识重复")
        state = read(folder / "paper.json")
        source = hashlib.sha256((folder / "model.json").read_bytes()).hexdigest()
        if state["model"] != source:
            raise ValueError("模型摘要不吻合")
        if state["first"] + 3600 * len(state["hours"]) != step:
            raise ValueError(f"{uid} 尚未结算到共同终点")
        audit = recompute(folder.parent, folder.name)
        if (
            audit["invalid"]
            or audit["deferred"]
            or audit["valid"] + 2 * len(audit["combined"]) != audit["completed"]
        ):
            raise ValueError(f"{uid} 尚未完成净值核对")
        title = names.get((COHORTS[batch], folder.name), folder.name)
        results = cycle(folder, prices)
        check = math.fsum(h["net"] for h in results)
        reference = audit["net_valid"] + math.fsum(h["net"] for h in audit["combined"])
        if abs(reference - check) > 1.0e-6:
            raise ValueError("各段归因无法还原实际净收益")
        row_terms = Counter()
        affected = []
        for item in results:
            item["evidence"] = verdict(item)
            item["revision"] = update(registry, uid, source, item, step)
            symbols = item.pop("symbols")
            for symbol, pnl in symbols.items():
                components.append([uid, utc(item["start"]), utc(item["end"]), symbol, pnl])
            if item["net"] < -1.0e-9:
                row_terms[item["driver_text"]] += 1
            if item["skipped"] or item["combined"]:
                affected.append(item["start"])
            if item["score"] is not None:
                directions[uid, item["signal_at"]] = [
                    uid,
                    utc(item["signal_at"]),
                    utc(item["cutoff"]),
                    item["horizon"],
                    item["score"],
                    item["threshold"],
                    item["long_switch"],
                    item["target_move"],
                    item["direction_grade"],
                ]
            r = item
            rows.append(
                [
                    uid,
                    COHORTS[batch],
                    title,
                    utc(r["start"]),
                    utc(r["end"]),
                    (r["end"] - r["start"]) // 3600,
                    r["net"],
                    r["driver_text"],
                    r["evidence"],
                    r["action"],
                    r["scene"],
                    utc(r["signal_at"]),
                    utc(r["cutoff"]),
                    r["score"],
                    r["threshold"],
                    r["horizon"],
                    r["long_switch"],
                    r["target_move"],
                    r["direction_grade"],
                    r["universe"],
                    r["up"],
                    r["gross"],
                    r["signed"],
                    r["max_share"],
                    r["worst"],
                    r["worst_net"],
                    *[r["parts"][k] for k in CAUSES],
                    r["trades"],
                    r["configured_delay"],
                    r["fill_offset"],
                    r["book_age"],
                    r["unmatched"],
                    r["hold_net"],
                    r["rebalance_edge"],
                    r["lead_seconds"],
                    r["method"],
                    r["revision"],
                    r["cost_flip"],
                ]
            )
        n = len(state["hours"])
        losses = sum(row_terms.values())
        main = row_terms.most_common(1)[0][0] if losses else None
        summary = dict(
            key=uid,
            cohort=COHORTS[batch],
            label=title,
            hours=n,
            intervals=len(results),
            losses=losses,
            rate=check / n if n else None,
            net=check,
            main=main,
            model=source,
            affected=affected,
            loss_by_driver=dict(row_terms),
            cost_flips=sum(x["cost_flip"] for x in results),
        )
        summaries.append(summary)
        individual[uid] = dict(summary=summary, rows=results)
    if not summaries:
        raise ValueError("没有可分析的账户")
    fields = [
        "账户",
        "批次",
        "策略",
        "开始 UTC",
        "截至 UTC",
        "小时数",
        "净收益 USDT",
        "最大负贡献",
        "当前解释",
        "动作",
        "原策略状态",
        "实际采用的信号时点 UTC",
        "信号行情截止 UTC",
        "方向评分",
        "转多门槛",
        "预测小时",
        "是否触发转多",
        "到期实际收益率",
        "预测方向",
        "本段等权市场收益率",
        "上涨合约数",
        "总仓位 USDT",
        "净敞口 USDT",
        "最大持仓占比",
        "最差合约",
        "最差合约损益",
        *[text + "贡献 USDT" for text in CAUSES.values()],
        "成交笔数",
        "设定延迟秒",
        "扣除设定延迟后最迟成交偏移秒",
        "回执最大报价年龄秒",
        "缺回执数",
        "原仓不动净收益",
        "调仓增量",
        "当期提前决策秒",
        "估值口径",
        "解释版本",
        "成本改变盈亏符号",
    ]
    if any(len(item) != len(fields) for item in rows):
        raise ValueError("归因列数不一致")
    write(output / "intervals.csv", fields, rows)
    write(output / "losses.csv", fields, [item for item in rows if item[6] < -1.0e-9])
    write(output / "contracts.csv", ["账户", "开始 UTC", "截止 UTC", "合约", "净贡献 USDT"], components)
    write(
        output / "regime-outcomes.csv",
        [
            "账户",
            "决策 UTC",
            "数据截止 UTC",
            "预测时长",
            "方向评分",
            "转多门槛",
            "触发转多",
            "模型定义下实际收益率",
            "方向核对",
        ],
        list(directions.values()),
    )
    write(
        output / "strategies.csv",
        [
            "账户",
            "批次",
            "策略",
            "小时",
            "结算段数",
            "亏损段数",
            "净收益",
            "每小时净收益",
            "最多亏损类型",
            "成本改变盈亏符号次数",
            "模型摘要",
        ],
        [
            [
                x[k]
                for k in (
                    "key",
                    "cohort",
                    "label",
                    "hours",
                    "intervals",
                    "losses",
                    "net",
                    "rate",
                    "main",
                    "cost_flips",
                    "model",
                )
            ]
            for x in summaries
        ],
    )
    atomic_json(log, registry)
    aggregate = dict(
        through=step,
        accounts=summaries,
        segments=len(rows),
        losses=sum(s["losses"] for s in summaries),
        changes=sum(len(x) - 1 for x in registry.values()),
        components=CAUSES,
    )
    for name, content in individual.items():
        atomic_json(output / (name + ".json"), dict(through=step, **content))
    atomic_json(output / "index.json", aggregate)
    print(utc(step), len(summaries), len(rows), aggregate["losses"], len(directions), aggregate["changes"])


def main():
    cli = argparse.ArgumentParser()
    for arg in ("live", "original", "aligned", "quotes", "output"):
        cli.add_argument("--" + arg, type=Path, required=True)
    a = cli.parse_args()
    build(a.live, a.original, a.aligned, a.quotes, a.output)


if __name__ == "__main__":
    main()
