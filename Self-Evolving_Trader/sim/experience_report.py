from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from microstructure.watch import atomic_json
from .basket import utc
from .group_ledger import read
from .live_table import write
from .trader_plans import ledger
from .trader_view import ACTIONS


def grade_decision(case):
    test = case["decision"]["challenger"]
    key = case["decision"]["choice"]
    observed = case["counterfactual"]
    meta = case["meta"]
    single = observed["options"].get(test, {})
    hold = (observed["six_hours"] or {}).get(test, {})
    restored = observed["return_after_one"].get(test, {})
    return [
        case["card_id"],
        meta["account"],
        utc(meta["decision_time"]),
        utc(meta["first_end"]),
        meta["source"],
        case["market_context"]["regime"],
        case["category"],
        case["reason"],
        case["objection"],
        ACTIONS[key],
        case["invalidate"],
        case["result"]["net"],
        case["result"]["driver"],
        case["result"]["worst"],
        ACTIONS[test],
        single.get("net"),
        single.get("delta"),
        single.get("change_loss"),
        single.get("foregone"),
        (observed["six_hours"] or {}).get("scheduled", {}).get("net"),
        hold.get("net"),
        hold.get("delta"),
        restored.get("net"),
        restored.get("delta"),
        case["status"],
        case["lesson"],
        meta["version"],
        utc(meta["available_ms"] // 1000),
        len(case["decision"]["references"]),
        case["after"],
    ]


def timeline(records):
    for card in records:
        for step in card["versions"]:
            yield [
                card["card_id"],
                utc(step["at"] // 1000),
                utc(step["end"]),
                step["reason"],
                step["status"],
                step["evidence"],
                step["result"],
            ]


def alternatives(cards):
    guesses = defaultdict(list)
    for card in cards:
        cf = card["counterfactual"]
        kind = card["meta"]["source"]
        for mode, choices in (
            ("首段", cf["options"]),
            ("持续六小时", cf["six_hours"]),
            ("一小时后恢复", cf["return_after_one"]),
        ):
            for action, stats in (choices or {}).items():
                if action == "scheduled":
                    continue
                guesses[kind, mode, action].append((card["meta"]["decision_time"], stats["delta"]))
    return [
        dict(
            origin=key[0],
            window=key[1],
            action=ACTIONS[key[2]],
            count=len(items),
            stamps=len(set(t for t, _ in items)),
            positive=sum(v > 1.0e-6 for _, v in items),
            average=fmean(v for _, v in items),
        )
        for key, items in sorted(guesses.items())
    ]


def export(cards, output):
    registry = read(cards / "index.json")
    store = ledger(cards)
    samples = [r for lst in store.values() for r in lst]
    samples.sort(key=lambda c: (c["meta"]["decision_time"], c["card_id"]))
    if registry["count"] != len(samples) or not samples:
        raise ValueError("经验记录总数不符")
    classified = Counter(c["status"] for c in samples)
    columns = [
        "经验卡",
        "账户",
        "决策 UTC",
        "首段结束 UTC",
        "生成方式",
        "市场状态",
        "情景",
        "交易依据",
        "反向证据与风险",
        "首选动作",
        "调整条件",
        "原净收益",
        "主要亏损分项",
        "亏损最大合约",
        "检验动作",
        "首段备选净收益",
        "首段相对增量",
        "首段损失减少",
        "首段正收益减少",
        "原策略六小时净收益",
        "持续调整六小时净收益",
        "持续调整相对增量",
        "一小时后恢复的六小时净收益",
        "一小时后恢复的相对增量",
        "验证状态",
        "经验",
        "版本",
        "发表 UTC",
        "引用案例数",
        "复盘",
    ]
    output.mkdir(exist_ok=True, parents=True)
    write(output / "decisions.csv", columns, [grade_decision(card) for card in samples])
    write(
        output / "edits.csv",
        ["经验卡", "发布时间 UTC", "依据截至 UTC", "修订理由", "验证状态", "当时结论", "结果摘要"],
        list(timeline(samples)),
    )
    for uid, group in store.items():
        group.sort(key=lambda x: x["meta"]["decision_time"])
        atomic_json(output / (uid + ".json"), dict(uid=uid, through=registry["through"], cards=group))
    aggregate = dict(
        through=registry["through"],
        collection=registry["collection"],
        total=len(samples),
        accounts=len(store),
        status=dict(classified),
        categories=dict(Counter(c["category"] for c in samples)),
        live=sum(v["meta"]["source"] == "事前记录" for v in samples),
        updated=sum(v["meta"]["version"] > 1 for v in samples),
        resolved=sum(bool(v["counterfactual"]["six_hours"]) for v in samples),
        references=sum(len(v["decision"]["references"]) for v in samples),
        actions=ACTIONS,
        outcomes=alternatives(samples),
    )
    atomic_json(output / "index.json", aggregate)
    print(
        utc(aggregate["through"]),
        len(store),
        len(samples),
        aggregate["live"],
        aggregate["resolved"],
        aggregate["updated"],
    )
    return aggregate


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--cards", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    export(args.cards, args.output)


if __name__ == "__main__":
    main()
