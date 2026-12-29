from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256

from .feedback import require

ACTIONS = ("原价", "调整一档", "调整两档", "动态改价", "延长等待", "放弃")
ADVISORY = {"已支持", "强证据"}


@dataclass(frozen=True)
class EvidenceRule:
    threshold: float
    pause_gap: int
    strong_votes: int
    strong_gap: int


def identifier(parts):
    raw = json.dumps(
        parts, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode()
    return sha256(raw).hexdigest()


def credit(case, method):
    choice = case["paths"][method]
    return (choice["net"] - case["paths"][ACTIONS[0]]["net"]) / case["risk"]


def candidate(case, rule):
    items = case["paths"]
    if not case["complete"] or case["context"] is None:
        return None
    base, near, far = (items[k] for k in ACTIONS[:3])
    if len({float(v["limit"]) for v in (base, near, far)}) != 3:
        return None
    differences = [credit(case, k) for k in ACTIONS[1:3]]
    rest = [credit(case, k) for k in ACTIONS[3:5]]
    if min(differences) >= rule.threshold and min(rest) > -rule.threshold:
        direction = 1
        label = "错过盈利" if not base["filled"] else "改善入场"
    elif max(differences) <= -rule.threshold and max(rest) < rule.threshold:
        direction = -1
        label = "避免亏损" if not base["filled"] else "保留原价"
    else:
        return None
    method = ACTIONS[1] if direction * differences[0] >= direction * differences[1] else ACTIONS[2]
    return {"method": method, "direction": direction, "label": label}


def grade(support, opposed, total, rule):
    gap = support - opposed
    if -gap >= rule.pause_gap:
        return "暂停"
    if not support and not opposed:
        return "待验证"
    if gap <= 0:
        return "有争议"
    if (
        support >= rule.strong_votes
        and gap >= rule.strong_gap
        and total / (support + opposed) >= rule.threshold
    ):
        return "强证据"
    return "已支持"


def advice(card):
    if card is None or card["status"] not in ADVISORY:
        return None
    return card["method"] if card["direction"] == 1 else ACTIONS[0]


def learn(cases, rule):
    require(
        rule.threshold > 0 and min(rule.pause_gap, rule.strong_votes, rule.strong_gap) > 0,
        "经验参数不符合要求",
    )
    scenarios = {}
    events = {}
    decisions = []
    pending = defaultdict(list)
    rows = sorted(cases, key=lambda e: (e["start"], e["id"]))
    for case in rows:
        uid = case["id"]
        signature = identifier(case)
        if uid in events:
            require(events[uid] == signature, "同一入场事件存在相互冲突的复盘")
            continue
        events[uid] = signature
        require(
            case["start"] < case["end"] <= case["known"] and math.isfinite(case["risk"]) and case["risk"] > 0,
            "时点或风险金额异常",
        )
        require(set(case["paths"]) == set(ACTIONS), "替代方案不齐")
        if case["complete"]:
            require(
                all(v["net"] is not None and math.isfinite(v["net"]) for v in case["paths"].values()),
                "未核实的入场结果",
            )
        if case["context"] is None:
            decisions.append(
                {"id": uid, "reference": None, "advice": None, "result": "场景不全", "contribution": None}
            )
            continue
        key = identifier(case["context"])
        eligible = pending[key]
        while eligible and eligible[0][0]["known"] <= case["start"]:
            old, record = eligible.pop(0)
            close_case(old, record, scenarios, key, rule)
        card = scenarios.get(key)
        entry = {
            "id": uid,
            "reference": card["id"] if card else None,
            "statusAtDecision": card["status"] if card else None,
            "advice": advice(card),
            "start": case["start"],
            "end": case["end"],
            "applied": False,
            "contribution": None,
        }
        decisions.append(entry)
        eligible.append((case, entry))
        eligible.sort(key=lambda item: item[0]["known"])
    for key, items in pending.items():
        for case, record in items:
            close_case(case, record, scenarios, key, rule)
    return list(scenarios.values()), decisions


def close_case(case, record, scenarios, key, rule):
    if not case["complete"]:
        record["result"] = "结果缺失"
        return
    current = scenarios.get(key)
    if current is None:
        qualified = candidate(case, rule)
        if not qualified:
            record["result"] = "未达到双方案门槛"
            return
        record["result"] = "形成候选"
        scenarios[key] = {
            **qualified,
            "id": case["id"],
            "context": case["context"],
            "available": case["known"],
            "end": case["end"],
            "support": 0,
            "opposed": 0,
            "totalR": 0.0,
            "status": "待验证",
            "history": [],
        }
        return
    if record["reference"] != current["id"] or case["start"] < current["end"]:
        record["result"] = "时间重叠或经验尚未可用"
        return
    diff = current["direction"] * credit(case, current["method"])
    record["deltaR"] = diff
    if diff >= rule.threshold:
        current["support"] += 1
        result = "支持"
    elif diff <= -rule.threshold:
        current["opposed"] += 1
        result = "反驳"
    else:
        result = "无明显差异"
    if result != "无明显差异":
        current["totalR"] += diff
    current["end"] = case["end"]
    current["available"] = case["known"]
    current["status"] = grade(current["support"], current["opposed"], current["totalR"], rule)
    record["result"] = result
    current["history"].append(
        {
            "event": case["id"],
            "known": case["known"],
            "result": result,
            "deltaR": diff,
            "status": current["status"],
        }
    )
