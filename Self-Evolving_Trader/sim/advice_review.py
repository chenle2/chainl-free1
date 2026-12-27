from __future__ import annotations

from collections import Counter, defaultdict
import math

from .basket import utc
from .group_ledger import read
from .live_table import write
from .regime_observation import digest
from .trader_view import ACTIONS
from .action_effect import paired


def evidence(item):
    state = item["meta"]
    action = item["decision"]["choice"]
    if state["source"] != "事前记录":
        raise ValueError("历史重演不得进入实时成绩")
    if not state["data_until"] <= state["issued_ms"] * 0.001 < state["decision_time"]:
        raise ValueError("计划晚于决策时点")
    book = item["counterfactual"]
    result = dict(
        uid=state["account"],
        stamp=state["decision_time"],
        choice=action,
        rule=ACTIONS[action],
        references=len(item["decision"]["references"]),
        category=item["category"],
        changed=action != "scheduled",
        revised=item["decision"]["revision"] is not None,
        instruments=item["decision"]["vulnerable"] if action == "focus" else [],
    )
    for key, field in (("options", "first"), ("six_hours", "extended"), ("return_after_one", "resumed")):
        variants = book[key]
        row = None
        if variants and action in variants and "scheduled" in variants:
            baseline = variants["scheduled"]
            entry = variants[action]
            if abs(entry["net"] - baseline["net"] - entry["delta"]) > 1.0e-6:
                raise ValueError("检验动作净收益差异有误")
            row = dict(
                control=baseline["net"],
                candidate=entry["net"],
                edge=entry["delta"],
                decline=entry["change_loss"],
                missed=entry["foregone"],
                pnl_cost=entry["fees"] - baseline["fees"],
            )
            comparison = paired(variants, action)
            row["pause"] = (
                comparison["pause"] if comparison else entry["delta"] if action == "defer" else None
            )
            row["cut"] = comparison["cut"] if comparison else 0.0 if action == "defer" else None
            row["opposite"] = comparison["opposite"] if comparison else False
        result[field] = row
    return result


def totals(records, key):
    valid = [r for r in records if r[key] is not None]
    if not valid:
        return dict(samples=0, pending=len(records))
    delta = [r[key]["edge"] for r in valid]
    split = [r[key] for r in valid if r[key]["cut"] is not None]
    hours = 1 if key == "first" else 6
    n = len(valid)

    def average(field):
        return math.fsum(e[key][field] for e in valid) / (n * hours)

    return dict(
        samples=n,
        pending=len(records) - n,
        origins=len(set(r["stamp"] for r in valid)),
        up=sum(x > 1.0e-7 for x in delta),
        down=sum(x < -1.0e-7 for x in delta),
        flat=sum(abs(x) <= 1.0e-7 for x in delta),
        rate=average("candidate"),
        base=average("control"),
        average=average("edge"),
        loss=average("decline"),
        missed=average("missed"),
        costs=average("pnl_cost"),
        split=len(split),
        pause=math.fsum(v["pause"] for v in split) / (hours * len(split)) if split else None,
        cut=math.fsum(v["cut"] for v in split) / (hours * len(split)) if split else None,
        conflicts=sum(bool(v["opposite"]) for v in split),
    )


def compile_actions(live, through):
    root = live / "experience"
    items = []
    for path in sorted(root.glob("*.*.json")):
        record = read(path)
        if record["through"] != through:
            raise ValueError("经验卡截至时间不一致")
        for entry in record["cards"]:
            if entry["meta"]["source"] == "事前记录":
                if entry["meta"]["first_end"] - entry["meta"]["decision_time"] != 3600:
                    continue
                items.append(evidence(entry))
    items.sort(key=lambda r: (r["stamp"], r["uid"]))
    grouped = defaultdict(list)
    for entry in items:
        grouped[entry["stamp"]].append(entry)
    ordered = []
    for when, day in grouped.items():
        receipt = read(live / "case-audits" / f"{when}.json")
        proposal = live / "proposals" / f"{when}.json"
        if receipt["snapshot"] != digest(proposal) or receipt["verified_ms"] >= when * 1000:
            raise ValueError("本机核验时间或计划文件有误")
        actions = read(proposal)["plans"]
        if len(day) != len(set(row["uid"] for row in day)) or receipt["accounts"] != len(actions):
            raise ValueError("账户重复")
        for row in day:
            if row["choice"] != actions[row["uid"]]["choice"]:
                raise ValueError("事前动作与经验卡不符")
        changed = [r for r in day if r["changed"]]
        ordered.append(
            dict(
                start=when,
                applications=len(day),
                locked=len(actions),
                changed=len(changed),
                references=sum(r["references"] for r in day),
                revised=sum(r["revised"] for r in day),
                kinds=dict(Counter(r["rule"] for r in changed)),
                targets=dict(Counter(s for r in changed for s in r["instruments"])),
                first=totals(changed, "first"),
                extended=totals(changed, "extended"),
                resumed=totals(changed, "resumed"),
            )
        )
    rows = []
    for val in items:
        rows.append(
            [
                utc(val["stamp"]),
                val["uid"],
                val["category"],
                val["rule"],
                "、".join(val["instruments"]),
                val["references"],
                int(val["revised"]),
                *(
                    (val[scope] or {}).get(field)
                    for scope in ("first", "extended", "resumed")
                    for field in ("control", "candidate", "edge", "decline", "missed", "pause", "cut")
                ),
            ]
        )
    write(
        root / "prospective.csv",
        [
            "生效 UTC",
            "账户",
            "情景",
            "事前动作",
            "涉及合约",
            "引用数量",
            "经验改变决策",
            *[
                scope + field
                for scope in ("首小时", "持续六小时", "首小时后恢复")
                for field in (
                    "原收益",
                    "新收益",
                    "增量",
                    "损失减少",
                    "正收益减少",
                    "暂缓调仓增量",
                    "额外减仓增量",
                )
            ],
        ],
        rows,
    )
    changed = [r for r in items if r["changed"]]
    return dict(
        hours=len(grouped),
        samples=len(items),
        changed=len(changed),
        history=ordered,
        all_initial=totals(items, "first"),
        changed_initial=totals(changed, "first"),
        changed_full=totals(changed, "extended"),
        changed_restored=totals(changed, "resumed"),
    )
