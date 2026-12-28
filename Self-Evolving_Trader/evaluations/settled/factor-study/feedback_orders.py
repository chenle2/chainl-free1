from __future__ import annotations
from pathlib import Path
import time
import sys
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.synchronized import wait_for
from pilot_signal_freeze import review
from pilot_public_book import stamp
from pilot_arrival_quotes import data, QUICK, ROOT as POST
from pilot_prompt_quotes import quotes
from pilot_prompt_policy import number as dec, down, guarded_order, CUT, FEE, SLIP, DRIFT, D
from pilot_confirm_ticket import price_order
from feedback_decision import START, HOUR, BEFORE, KEY, SPEC, ROOT

CONDITIONS = ("原量", "固定1.5倍", "固定2倍", "模拟反馈", "对照方向", "计入交易所拒绝")


def propose(goal, tape, terms, ratio, left):
    if not tape:
        return None, "盘口缺失"
    if ratio == 1:
        return price_order(goal, tape, CUT)
    require(ratio in (1.5, 2.0), "放大倍数不在对照范围")
    step = dec(goal["step"])
    tick = dec(goal["tick"])
    qty = down(dec(goal["qty"]) * dec(ratio), step)
    price = dec(goal["reference"]) * (1 + DRIFT)
    trigger = price * (1 - goal["side"] * CUT)
    loss = price * (CUT + FEE) + trigger * (SLIP + FEE) + max(tick / 2, trigger * D(".0002"))
    item, reason = guarded_order(goal, tape, terms, min(left, qty * loss))
    if item:
        require(
            dec(item["qty"]) <= qty and dec(item["notional"]) <= D(6) * dec(ratio), "实得合约超过设定上限"
        )
    return item, reason


def options(prepared, receipt, books, terms):
    outputs = []
    for i, setting in enumerate(CONDITIONS):
        orders = []
        skipped = []
        budget = dec(SPEC["预算"])
        for goal in receipt["result"]["targets"]:
            name = goal["symbol"]
            context = prepared["universe"][name]
            require(
                context["side"] == goal["side"] and abs(float(goal["weight"]) - context["weight"]) < 1.0e-9,
                "目标与成交前信息不匹配",
            )
            ratio = (1.0, 1.5, 2.0, context["choice"], context["opposite"], context["afterRefusal"])[i]
            order, reason = propose(goal, books.get(name), terms[name], ratio, budget)
            if reason or dec(order["loss_at_stop"]) > budget:
                skipped.append([name, reason or "保护金额超出预算"])
                continue
            budget -= dec(order["loss_at_stop"])
            orders.append(dict(order, mult=ratio))
        require(0 <= budget <= dec(SPEC["预算"]) and len(orders) <= 2, "预算或持仓数量异常")
        outputs.append(dict(policy=setting, orders=orders, skipped=skipped, remaining=str(budget)))
    for i, j in [(0, 0), (2, 1)]:
        actual = [{k: v for k, v in item.items() if k != "mult"} for item in outputs[i]["orders"]]
        require(actual == receipt["result"]["fresh"][j]["orders"], "独立核对数量与原先报价不一致")
    return outputs


def pending():
    saved = read(BEFORE)
    plan, _ref = review(HOUR, False)
    require(
        saved["plan"] == KEY
        and saved["data"]["decision"] == _ref
        and saved["data"]["priorAt"] <= saved["issued"] < START * 1000,
        "反馈时间或版本无效",
    )
    require(saved["program"] == digest(Path(__file__).with_name("feedback_decision.py")), "预登记程序不一致")
    return saved, plan


def audit(at, saved, plan):
    frame, proof = data(at)
    raw = read(QUICK / str(at) / "quote.json")
    require(
        frame["action"] == at
        and proof["published"] < (at + 60) * 1000
        and frame["source"] == digest(QUICK / str(at) / "quote.json"),
        "时点不一致",
    )
    names = sorted(r["symbol"] for r in raw["quotes"])
    valid = quotes(raw["quotes"], at, names, frame["minutes"], frame["verified"])
    terms = plan["data"]["rules"]["perp"]["rules"]
    return dict(
        decision=digest(BEFORE),
        source=proof["file"],
        clock=proof["published"],
        before=frame["before"],
        data=options(saved["data"], frame, valid, terms),
        module=digest(Path(__file__)),
    )


def record():
    saved, plan = pending()
    require(stamp() < START * 1000, "不得补作决策")
    pre = ROOT / "prepared.json"
    frozen(pre, dict(at=START, issued=stamp(), desk=digest(BEFORE), program=digest(Path(__file__))))
    wait_for(START)
    while not (QUICK / str(START) / "receipt.json").exists():
        if stamp() > (START + 60) * 1000:
            raise TimeoutError("缺少承诺的报价")
        time.sleep(0.012)
    outcome = audit(START, saved, plan)
    now = stamp()
    require(now < (START + 60) * 1000, "签发迟到")
    frozen(ROOT / "sizing.json", dict(result=outcome, prior=digest(pre), issued=now))
    print("模拟决策已记录", now - START * 1000, "毫秒")


def replay():
    saved, plan = pending()
    measured = read(ROOT / "sizing.json")
    original = read(ROOT / "prepared.json")
    require(
        saved["issued"] <= original["issued"] < START * 1000 and original["desk"] == digest(BEFORE),
        "缺少事前依据",
    )
    require(
        measured["prior"] == digest(ROOT / "prepared.json")
        and measured["result"] == audit(START, saved, plan),
        "决策复核不一致",
    )
    journal = read(POST / str(START) / "500.json")
    require(measured["result"]["clock"] <= measured["issued"] <= journal["opened"], "发布晚于下单对照")
    print("收到决策至发起报价间隔毫秒", journal["opened"] - measured["issued"])
    return measured["result"]["data"], journal


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record()
    elif sys.argv[1] == "verify":
        replay()
    else:
        raise ValueError("任务名称错误")
