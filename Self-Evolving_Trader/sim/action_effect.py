from __future__ import annotations

import math
from statistics import median


REDUCTIONS = ("half", "focus", "exit")


def paired(options, action):
    if not options or action not in REDUCTIONS or action not in options or "defer" not in options:
        return None
    total = options[action]["delta"]
    defer = options["defer"]["delta"]
    effect = round(total - defer, 8)
    if not math.isfinite(total + defer + effect):
        raise ValueError("收益差含有无效数值")
    if abs(effect) < 1.0e-7:
        finding = "减仓后与仅暂缓调仓持平"
    elif total > 1.0e-7 and effect < 0:
        finding = "总体改善来自暂缓调仓，额外减仓降低了收益"
    elif total < -1.0e-7 and effect > 0:
        finding = "暂缓调仓造成损失，减仓抵消了部分损失"
    elif effect > 0:
        finding = "额外减仓提高了收益"
    else:
        finding = "额外减仓降低了收益"
    return dict(
        combined=total,
        pause=defer,
        cut=effect,
        finding=finding,
        opposite=bool(total * effect < 0.0 and min(abs(total), abs(effect)) > 1.0e-7),
    )


def separate(card):
    variant = card["decision"]["challenger"]
    observed = card["counterfactual"]
    result = {tag: paired(observed.get(tag), variant) for tag in ("options", "six_hours", "return_after_one")}
    initial = result["options"]
    if initial is None or not any(v is not None and abs(v["pause"]) > 1.0e-7 for v in result.values()):
        return card
    revised = dict(card, meta=dict(card["meta"]), components=result)
    pieces = []
    for label, tag in (("首段", "options"), ("六小时", "six_hours"), ("一小时后恢复", "return_after_one")):
        row = result[tag]
        if row is None or abs(row["pause"]) <= 1.0e-7:
            continue
        pieces.append(
            f"{label}暂缓调仓 {row['pause']:+.3f} USDT，额外减仓 {row['cut']:+.3f} USDT。{row['finding']}。"
        )
    revised["after"] = card["after"] + "".join(pieces)
    if initial["opposite"]:
        revised["lesson"] = (
            initial["finding"] + "。下次分别比较执行原计划、暂缓调仓和减仓，单独核算每个动作的收益。"
        )
    return revised


def outcome_prior(action, options):
    reference = options.get(action, {}).get("delta")
    pair = paired(options, action)
    if not pair:
        return dict(full=reference, pause=None, additional=None)
    return dict(full=reference, pause=pair["pause"], additional=pair["cut"])


def revised_choice(action, history, minimum):
    others = [a for a in history if a["candidate"] == action and a["edge"] is not None]
    if action == "scheduled" or len(others) < minimum:
        return action, None
    aggregate = [v["edge"] for v in others]
    unhelpful = median(aggregate) < -1.0e-7 and math.fsum(aggregate) < -1.0e-7
    if action in REDUCTIONS:
        complete = [v for v in others if v.get("incremental") is not None and v.get("pause") is not None]
        if len(complete) >= minimum:
            cut = [v["incremental"] for v in complete]
            pause = [v["pause"] for v in complete]
            if median(cut) < -1.0e-7 and math.fsum(cut) < -1.0e-7:
                if median(pause) > 1.0e-7 and math.fsum(pause) > 1.0e-7 and not unhelpful:
                    return "defer", "相似记录中，暂缓调仓有利而额外减仓不利。本次只延后调整。"
                return "scheduled", "分开检验后，额外减仓的平均和中位收益均为负，保留原方案。"
    if unhelpful:
        return "scheduled", "相似场景中原有改动的平均和中位净收益都更低，本轮保留对照策略。"
    return action, None
